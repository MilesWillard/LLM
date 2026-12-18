"""Generate text from a checkpoint.

  python sample.py runs/NAME                          # uses runs/NAME/final.pt, asks for a prompt
  python sample.py runs/NAME/ckpt/latest.pt --prompt "It was the best of times" --num-samples 3 --seed 1
  python sample.py runs/NAME --temperature 0.7 --top-p 0.9 --max-new-tokens 300

The model is rebuilt from the config stored in the checkpoint, and the tokenizer
and context length come from the checkpoint too (override with --tokenizer).
"""
import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llm import train_utils
from llm.config import device
from llm.paths import LLM_PATH


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="a .pt file, or a run folder (uses its final.pt)")
    parser.add_argument("--prompt", type=str, default=None, help="if omitted, you're asked for one")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=None, help="nucleus sampling, e.g. 0.9 (off by default)")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None, help="fix this to compare models on the same draws")
    parser.add_argument("--tokenizer", type=Path, default=None, help="override the tokenizer stored in the checkpoint")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the decode step: ~1.6x faster per token, but ~2 s extra startup, "
                             "so only worth it for long generations (roughly 4k+ tokens per run)")
    args = parser.parse_args()
    if args.checkpoint.is_dir():
        args.checkpoint = args.checkpoint / "final.pt"
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    return args


def next_token(logits, temperature, top_p):
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p is not None:
        # keep the smallest set of tokens whose probabilities add up to top_p
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        outside = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(outside, 0.0)
        choice = torch.multinomial(sorted_probs / sorted_probs.sum(), 1)
        return sorted_idx[choice]
    return torch.multinomial(probs, 1)


class GraphedDecode:
    """The default decode step: model(token, pos=position) captured once in a CUDA graph, so each token is
    one graph replay instead of ~600 separate kernel launches from Python (decode at batch 1 is
    launch-bound). ~680 tok/s on the RTX PRO 6000, with no compile time (experiments.md, Dec 12).
    Capturing allocates the KV cache; generate() reuses those buffers (setup_cache keeps same-shape
    buffers and reset_cache(free=False) doesn't free them), so the graph stays valid for every sample.
    The warm-up runs write junk into the cache, which each prefill overwrites."""

    def __init__(self, model, batch_size, context):
        dev = model.rope_cos.device
        model.setup_cache(batch_size, max_len=min(context, model.max_context))
        self.tokens = torch.zeros((batch_size, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        with torch.inference_mode():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):  # warm-up outside the graph (lazy init, cuBLAS handles)
                for _ in range(3):
                    model(self.tokens, pos=self.pos)
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits = model(self.tokens, pos=self.pos)[:, -1, :]
        model.reset_cache(free=False)

    def __call__(self, tokens, pos):
        self.tokens.copy_(tokens)
        self.pos.copy_(pos)
        self.graph.replay()
        return self.logits.clone()  # the next replay overwrites self.logits


def compiled_decoder(model):
    """--compile: the one-token decode step, model(token, pos=position), under torch.compile(mode="reduce-overhead"):
    Inductor fuses the ~600 small kernels of a step and CUDA graphs replay them with one launch. Decode at
    batch 1 is launch-bound, so this is ~1080 tok/s vs ~680 for GraphedDecode on the RTX PRO 6000. The first
    call compiles: ~15 s cold, ~2 s with Inductor's cache from an earlier run (modal_sample.py keeps it),
    mostly Dynamo tracing, which is redone in every process (experiments.md, Dec 12). Shapes are
    fixed, so it compiles once per model and batch size."""
    step = torch.compile(lambda tokens, pos: model(tokens, pos=pos)[:, -1, :], mode="reduce-overhead", fullgraph=True)

    def decode(tokens, pos):
        torch.compiler.cudagraph_mark_step_begin()  # tell CUDA graphs the previous step's outputs are done
        return step(tokens, pos).clone()            # the graph's output buffer is reused by the next replay
    return decode


@torch.inference_mode()
def generate(model, decode, tokens, max_new_tokens, context, temperature, top_p):
    """Sample with the KV cache: one prefill over the prompt (positions 0..C-1), then one `decode` step
    per token at its own position. `decode` is GraphedDecode(...) or compiled_decoder(model)."""
    def prefill(window):
        return model(window, pos=torch.arange(window.shape[1], device=window.device))[0, -1, :]

    context = min(context, model.max_context)
    model.setup_cache(tokens.shape[0], max_len=context)  # reuses the previous sample's buffers
    pos = torch.zeros(1, dtype=torch.long, device=tokens.device)
    try:
        logits = prefill(tokens[:, -context:])
        filled = min(tokens.shape[1], context)
        for i in range(max_new_tokens):
            new = next_token(logits, temperature, top_p).view(1, 1)
            tokens = torch.cat((tokens, new), dim=1)
            if i == max_new_tokens - 1:
                break
            if filled == context:
                # Cache full. RoPE positions are relative to the window start, so sliding the window
                # changes every cached K: re-prefill the last `context` tokens.
                logits = prefill(tokens[:, -context:])
            else:
                pos.fill_(filled)  # the new token sits at position `filled`
                logits = decode(new, pos)[0]
                filled += 1
    finally:
        model.reset_cache(free=False)
    return tokens


def main():
    args = parse_args()
    ckpt = train_utils.load_checkpoint(args.checkpoint, device)
    model = train_utils.load_model(ckpt, device)
    model.eval()
    extra = ckpt.get("extra", {})
    context = extra.get("context", 1024)

    tok_path = args.tokenizer or (LLM_PATH / extra["tokenizer"] if "tokenizer" in extra else None)
    if tok_path is None:
        raise SystemExit("this checkpoint doesn't record its tokenizer; pass --tokenizer")
    tokenizer = Tokenizer.from_file(str(tok_path))

    prompt = args.prompt if args.prompt is not None else input("Enter text: ")
    prompt_ids = tokenizer.encode(prompt).ids
    if args.seed is not None:
        torch.manual_seed(args.seed)

    decode = compiled_decoder(model) if args.compile or device.type != "cuda" else GraphedDecode(model, 1, context)
    for i in range(args.num_samples):
        tokens = torch.tensor([prompt_ids], device=device)
        out = generate(model, decode, tokens, args.max_new_tokens, context, args.temperature, args.top_p)
        if args.num_samples > 1:
            print(f"\n===== sample {i + 1} =====")
        print(prompt + tokenizer.decode(out[0, len(prompt_ids):].tolist()), flush=True)


if __name__ == "__main__":
    main()
