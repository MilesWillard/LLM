"""Multi-turn chat with a fine-tuned (SFT) checkpoint, in your browser.

  uv run scripts/chat.py runs/sft_v1                    # opens http://127.0.0.1:8000
  uv run scripts/chat.py runs/sft_v1 --host 0.0.0.0     # reachable from other machines on your network
  uv run scripts/chat.py runs/sft_v1 --temperature 0.7 --top-p 0.9   # starting values (the page can change them)
  uv run scripts/chat.py runs/sft_v2 --context 32768    # a longer window than SFT used (YaRN models)

The KV cache lives for the whole conversation. Each new user turn is appended to it in one eager forward
pass at the current position, model(new_tokens, pos=...), so earlier turns are never prefilled again. The
first turn goes through the same append, starting at position 0. Replies are then decoded one token at a
time with sample.py's compiled decode step (CUDA graphs).

What the append feeds, for the conversation template in llm/sft_data.py:

    [<|im_end|> closing the previous reply]  <|im_start|><|user|> ...message... <|im_end|><|im_start|><|assistant|>

The <|im_end|> that ends a reply is sampled but never decoded (the reply is over), so it goes in at the start
of the next append. A reply you stop early gets an <|im_end|> too, so the conversation stays well formed.

The conversation can't be longer than the context window: the context the checkpoint was fine-tuned with (1024
tokens for sft_v1), or --context, up to the model's max context. Past the SFT context the model has only seen
plain text, never chats, so long conversations there are untested. When the window is full, the reply stops and
the page offers a new chat. Sliding the window would change every cached key (RoPE positions are relative to the
window start), so it would mean a full re-prefill anyway.

The server handles one request at a time on the main thread, which also owns the CUDA graphs. Stopping a
reply from the page closes its connection, and the server notices on its next write.
"""
import argparse
import json
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llm import train_utils
from llm.config import device
from llm.flash_decode import MAX_QUERIES
from llm.paths import LLM_PATH
from llm.sft_data import ChatTemplate, SPECIAL
from sample import compiled_decoder, next_token

PAGE = Path(__file__).with_name("chat.html")
APPEND_CHUNK = 2048  # tokens per forward pass when a turn is appended. The model returns logits for every token it's
                     # fed, 200 KB each in fp32, so a 30k-token turn in one pass would need 6 GB for them


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="a .pt file, or a run folder (uses its final.pt)")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other machines on your network")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 always takes the likeliest token")
    parser.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling; 1 turns it off")
    parser.add_argument("--context", type=int, default=None,
                        help="context window in tokens, up to the model's max context (default: the context it was "
                             "fine-tuned with). Longer than that is untested for chat")
    args = parser.parse_args()
    if args.checkpoint.is_dir():
        args.checkpoint = args.checkpoint / "final.pt"
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    return args


class ContextFull(Exception):
    pass


class Conversation:
    """One conversation held in the model's KV cache.

    `filled` tokens are in the cache, at positions 0..filled-1. `pending` are tokens that belong to the
    conversation but aren't in the cache yet (<|endoftext|> before the first turn, the <|im_end|> after a
    reply); the next append feeds them first."""

    def __init__(self, model, tokenizer, context):
        self.model, self.tokenizer = model, tokenizer
        self.template = ChatTemplate(tokenizer)
        self.context = min(context, model.max_context)
        self.decode = compiled_decoder(model)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)  # one tensor, so the decode graph is reused
        model.setup_cache(1, max_len=self.context)
        self.reset()

    def reset(self):
        # Nothing to clear in the cache: positions >= filled are masked out until they're overwritten.
        self.filled, self.pending = 0, [self.template.eot]
        self.messages = []  # [{"role", "content"}], for the page
        self.full = False

    def warm_up(self):
        """Autotune the attention kernels and compile the decode step now, so the first reply doesn't wait for it."""
        self.append([self.template.eot] * (MAX_QUERIES + 1))  # enough tokens to use the same kernel as a long user turn
        for _ in range(3):  # the first calls compile and record the CUDA graph
            self.pos.fill_(self.filled)
            self.decode(torch.tensor([[self.template.eot]], device=device), self.pos)
        self.reset()

    def append(self, ids):
        """Feed ids at positions filled..filled+n-1, APPEND_CHUNK at a time; returns the logits after the last."""
        for i in range(0, len(ids), APPEND_CHUNK):
            chunk = ids[i:i + APPEND_CHUNK]
            pos = torch.arange(self.filled, self.filled + len(chunk), device=device)
            logits = self.model(torch.tensor([chunk], device=device), pos=pos)[0, -1, :]
            self.filled += len(chunk)
        return logits

    def reply(self, message, temperature, top_p):
        """Add a user turn and generate the assistant's reply. Yields the reply's text a piece at a time.
        Raises ContextFull, before changing anything, if the user turn itself doesn't fit."""
        message = message.strip()
        for s in SPECIAL:  # typed as text, these would be read as the real special tokens
            message = message.replace(s, "")
        new = (self.pending + self.template.header("user") + self.tokenizer.encode(message).ids
               + [self.template.im_end] + self.template.header("assistant"))
        if self.full or self.filled + len(new) >= self.context:  # leave room for at least one reply token
            self.full = True
            raise ContextFull
        logits = self.append(new)
        self.pending = []
        self.messages.append({"role": "user", "content": message})
        reply_ids, sent = [], ""
        try:
            while True:
                token = int(next_token(logits, temperature, top_p))
                if token == self.template.im_end:
                    break
                reply_ids.append(token)
                self.pending = [token]  # sampled, not in the cache yet
                text = self.tokenizer.decode(reply_ids)
                if not text.endswith("\ufffd"):  # wait for the rest of a multi-byte character
                    yield text[len(sent):]
                    sent = text
                if self.filled == self.context:
                    self.full = True
                    break
                self.pos.fill_(self.filled)
                logits = self.decode(torch.tensor([[token]], device=device), self.pos)[0]
                self.filled += 1
                self.pending = []
        finally:  # also runs when the page stops the reply (the generator is closed)
            self.pending.append(self.template.im_end)
            self.messages.append({"role": "assistant", "content": self.tokenizer.decode(reply_ids)})

    def state(self):
        return {"messages": self.messages, "used": self.filled, "context": self.context, "full": self.full}


def make_handler(conv, name, defaults):
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def send_json(self, obj, status=200):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/state":
                self.send_json({**conv.state(), "model": name, **defaults})
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/reset":
                conv.reset()
                self.send_json(conv.state())
            elif self.path == "/chat":
                self.chat(body)
            else:
                self.send_error(404)

        def chat(self, body):
            """Streams newline-separated JSON: {"text"} pieces, then {"done", "reason", "used", ...}."""
            temperature = float(body.get("temperature", defaults["temperature"]))
            top_p = float(body.get("top_p", defaults["top_p"]))
            pieces = conv.reply(body.get("message", ""), temperature, None if top_p >= 1 else top_p)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()  # no Content-Length: the response ends when the connection closes
            n, start, reason = 0, time.time(), "end"
            try:
                for piece in pieces:
                    n += 1
                    self.wfile.write((json.dumps({"text": piece}) + "\n").encode())
            except ContextFull:
                reason = "full"
            except (BrokenPipeError, ConnectionResetError):  # the page pressed Stop
                pieces.close()
                return
            if conv.full:
                reason = "full"
            seconds = time.time() - start
            end = {"done": True, "reason": reason, "tok_per_s": n / seconds if n else 0, **conv.state()}
            try:
                self.wfile.write((json.dumps(end) + "\n").encode())
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


@torch.inference_mode()  # the whole app: the cache, the compiled step and every request
def main():
    args = parse_args()
    ckpt = train_utils.load_checkpoint(args.checkpoint, device)
    extra = ckpt.get("extra", {})
    if not extra.get("sft", False):
        raise SystemExit("this isn't a fine-tuned chat checkpoint (from sft.py): use sample.py for plain text")
    model = train_utils.load_model(ckpt, device)
    model.eval()
    tokenizer = Tokenizer.from_file(str(LLM_PATH / extra["tokenizer"])).compile()
    del ckpt

    sft_context = extra.get("context", 1024)
    context = sft_context if args.context is None else args.context
    if args.context is not None and not 16 <= args.context <= model.max_context:
        raise SystemExit(f"--context {args.context}: this model takes 16 to {model.max_context} tokens")
    if context > sft_context:
        print(f"context {context}: the model was fine-tuned on chats of up to {sft_context} tokens, so longer "
              f"conversations are untested", flush=True)
    conv = Conversation(model, tokenizer, context)
    print("compiling the decode step...", flush=True)
    start = time.time()
    conv.warm_up()
    print(f"ready in {time.time() - start:.1f} s", flush=True)

    name = args.checkpoint.parent.name if args.checkpoint.name == "final.pt" else args.checkpoint.stem
    defaults = {"temperature": args.temperature, "top_p": args.top_p}
    server = HTTPServer((args.host, args.port), make_handler(conv, name, defaults))
    url = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
    print(f"chatting with {name} at {url}  (Ctrl+C to quit)", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
