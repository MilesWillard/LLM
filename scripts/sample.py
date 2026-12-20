"""Generate text from a checkpoint.

  python sample.py runs/NAME                          # uses runs/NAME/final.pt, asks for a prompt
  python sample.py runs/NAME/ckpt/latest.pt --prompt "It was the best of times" --num-samples 3 --seed 1
  python sample.py runs/NAME --temperature 0.7 --top-p 0.9 --max-new-tokens 300
  python sample.py runs/BIG --draft runs/SMALL --num-draft 4   # speculative decoding

The model is rebuilt from the config stored in the checkpoint, and the tokenizer
and context length come from the checkpoint too. A fine-tuned checkpoint (from sft.py) is a chat model:
the prompt becomes a user turn in the chat template (llm/sft_data.py), and generation stops at <|im_end|>.

With --draft, the small model proposes --num-draft tokens at a time and the big one checks them in a single
step. The output follows the big model's distribution exactly; the draft only changes the speed. The draft
must use the same tokenizer.
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llm import train_utils
from llm.config import device
from llm.paths import LLM_PATH
from llm.sft_data import ChatTemplate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="a .pt file, or a run folder (uses its final.pt)")
    parser.add_argument("--prompt", type=str, default=None, help="if omitted, you're asked for one")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 always takes the likeliest token")
    parser.add_argument("--top-p", type=float, default=None, help="nucleus sampling, e.g. 0.9 (off by default)")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=None, help="fix this to compare models on the same draws")
    parser.add_argument("--draft", type=Path, default=None,
                        help="checkpoint or run folder of a small model, for speculative decoding")
    parser.add_argument("--num-draft", type=int, default=4, help="tokens the draft proposes per round (K)")

    args = parser.parse_args()
    for name in ("checkpoint", "draft"):
        path = getattr(args, name)
        if path is None:
            continue
        if path.is_dir():
            path = path / "final.pt"
            setattr(args, name, path)
        if not path.is_file():
            parser.error(f"{name} not found: {path}")
    if args.num_draft < 1:
        parser.error("--num-draft must be at least 1")
    return args


def token_probs(logits, temperature, top_p):
    """The distribution to sample from, after temperature and top-p: (..., vocab) logits -> probabilities."""
    if temperature == 0:  # greedy: all the probability on the likeliest token
        return torch.nn.functional.one_hot(logits.argmax(dim=-1), logits.shape[-1]).float()
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p is not None:
        # keep the smallest set of tokens whose probabilities add up to top_p
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        outside = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(outside, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)  # back to vocabulary order
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs


def next_token(logits, temperature, top_p):
    return torch.multinomial(token_probs(logits, temperature, top_p), 1)


def compiled_decoder(model):
    """The one-token decode step, model(token, pos=position), under torch.compile(mode="reduce-overhead"):
    Inductor fuses the ~600 small kernels of a step and CUDA graphs replay them with one launch. Decode at
    batch 1 is launch-bound, so this gives ~1080 tok/s on the RTX PRO 6000 (~320 without compile). The first
    call compiles: ~15 s cold, ~2 s with Inductor's cache from an earlier run (modal_sample.py keeps it),
    mostly Dynamo tracing, which is redone in every process (experiments.md, Dec 12). Shapes are
    fixed, so it compiles once per model and batch size."""
    step = torch.compile(lambda tokens, pos: model(tokens, pos=pos)[:, -1, :], mode="reduce-overhead",
                         fullgraph=True, dynamic=False)

    def decode(tokens, pos):
        torch.compiler.cudagraph_mark_step_begin()  # tell CUDA graphs the previous step's outputs are done
        return step(tokens, pos).clone()            # the graph's output buffer is reused by the next replay
    return decode


def compiled_verifier(model):
    """The speculative verify step: like compiled_decoder, but for K+1 tokens at once and returning the logits
    at all of them, (K+1, vocab). It compiles for one K, so keep K fixed within a run."""
    step = torch.compile(lambda tokens, pos: model(tokens, pos=pos)[0], mode="reduce-overhead",
                         fullgraph=True, dynamic=False)

    def verify(tokens, pos):
        torch.compiler.cudagraph_mark_step_begin()
        return step(tokens, pos).clone()
    return verify


@torch.inference_mode()
def generate(model, decode, tokens, max_new_tokens, context, temperature, top_p, stop_id=None):
    """Sample with the KV cache: one prefill over the prompt (positions 0..C-1), then one `decode` step
    per token at its own position. Stops after stop_id (e.g. <|im_end|>) if it's given: checking costs a
    GPU -> CPU sync per token."""
    def prefill(window):
        return model(window)[0, -1, :]

    context = min(context, model.max_context)
    model.setup_cache(tokens.shape[0], max_len=context)  # reuses the previous sample's buffers
    pos = torch.zeros(1, dtype=torch.long, device=tokens.device)
    try:
        logits = prefill(tokens[:, -context:])
        filled = min(tokens.shape[1], context)
        for i in range(max_new_tokens):
            new = next_token(logits, temperature, top_p).view(1, 1)
            tokens = torch.cat((tokens, new), dim=1)
            if i == max_new_tokens - 1 or (stop_id is not None and new.item() == stop_id):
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


def accept_draft(drafted, q, p):
    """The accept/reject rule of speculative sampling (Leviathan et al. 2023, Chen et al. 2023).
    drafted: (K,) tokens, token i drawn from q[i]. q: (K, vocab) draft and p: (K+1, vocab) target probabilities.
    Returns how many drafted tokens to keep and the token that follows them; together they're distributed
    exactly as if every token had been drawn from p."""
    K = len(drafted)
    q_drafted = q.gather(1, drafted[:, None])[:, 0]
    p_drafted = p[:K].gather(1, drafted[:, None])[:, 0]
    # Keep token i with probability min(1, p/q), and stop at the first one that isn't kept
    keep = torch.rand(K, device=q.device) * q_drafted < p_drafted
    n = int(keep.long().cumprod(0).sum())  # the one GPU -> CPU sync per round
    if n == K:
        return n, torch.multinomial(p[K], 1)  # all kept: the target's last row gives a free extra token
    # Rejected: draw the replacement from what q under-covers, max(p - q, 0). If rounding leaves nothing there
    # (p and q equal up to float error), draw from p.
    left = (p[n] - q[n]).clamp_min(0)
    return n, torch.multinomial(left if left.sum() > 0 else p[n], 1)


@torch.inference_mode()
def generate_speculative(model, decode, verify, draft, draft_decode, tokens, max_new_tokens, context,
                         temperature, top_p, num_draft, stats=None, stop_id=None):
    """generate(), but with the draft model proposing K = num_draft tokens per round and the target (`model`)
    checking them in one `verify` step, so a round yields 1 to K+1 tokens. Batch size 1.

    Between rounds both caches hold every token except the newest one, which is fed first in the next round.
    Rolling back rejected tokens needs no work: the next round starts at a smaller position, and the cache
    entries after it are masked out until they're overwritten. Once a round no longer fits in the cache,
    generate() finishes the job. `stats` (a dict) gets the number of rounds and of kept draft tokens.
    With stop_id, it stops after the round that produces it and cuts the tokens after it."""
    assert tokens.shape[0] == 1, "speculative decoding works on one sequence at a time"
    K, dev = num_draft, tokens.device
    context = min(context, model.max_context, draft.max_context)
    end = tokens.shape[1] + max_new_tokens
    stats = {} if stats is None else stats
    stats.update(rounds=0, kept=0)
    if max_new_tokens > 0 and tokens.shape[1] + 1 + K <= context:
        model.setup_cache(1, max_len=context)
        draft.setup_cache(1, max_len=context)
        try:
            draft(tokens)
            newest = next_token(model(tokens)[0, -1, :], temperature, top_p).view(1, 1)
            tokens = torch.cat((tokens, newest), dim=1)
            if stop_id is not None and newest.item() == stop_id:
                return tokens
            while tokens.shape[1] < end and tokens.shape[1] + K <= context:
                start = tokens.shape[1] - 1  # the newest token's position
                pos = torch.arange(start, start + K + 1, device=dev)
                # Separate (1, 1) tensors, not slices of a longer one: a slice has the longer tensor's strides,
                # which torch.compile guards on, so it would recompile every round.
                fed, q = [newest], []
                for i in range(K):
                    q.append(token_probs(draft_decode(fed[-1], pos[i:i + 1])[0], temperature, top_p))
                    fed.append(torch.multinomial(q[-1], 1).view(1, 1))
                fed_tokens = torch.cat(fed, dim=1)  # (1, K+1): the newest token, then the K drafted ones
                p = token_probs(verify(fed_tokens, pos), temperature, top_p)
                n, extra = accept_draft(fed_tokens[0, 1:], torch.stack(q), p)
                if n == K:
                    # The draft never saw its own last token, and nothing will overwrite that gap: fill it
                    draft_decode(fed[-1], pos[K:])
                newest = extra.view(1, 1)
                tokens = torch.cat((tokens, fed_tokens[:, 1:n + 1], newest), dim=1)
                stats["rounds"] += 1
                stats["kept"] += n
                if stop_id is not None:
                    hits = (tokens[0, start + 1:] == stop_id).nonzero()  # among this round's new tokens
                    if len(hits):
                        return tokens[:, :start + 2 + int(hits[0])]
        finally:
            model.reset_cache(free=False)
            draft.reset_cache(free=False)
    if tokens.shape[1] < end:
        return generate(model, decode, tokens, end - tokens.shape[1], context, temperature, top_p, stop_id)
    return tokens[:, :end]  # the last round can overshoot


def main():
    args = parse_args()
    ckpt = train_utils.load_checkpoint(args.checkpoint, device)
    model = train_utils.load_model(ckpt, device)
    model.eval()
    extra = ckpt.get("extra", {})
    context = extra.get("context", 1024)

    tok_path = (LLM_PATH / extra["tokenizer"] if "tokenizer" in extra else None)
    if tok_path is None:
        raise SystemExit("this checkpoint doesn't record its tokenizer")
    tokenizer = Tokenizer.from_file(str(tok_path)).compile()

    if args.draft is not None:
        draft_ckpt = train_utils.load_checkpoint(args.draft, device)
        draft_tok = draft_ckpt.get("extra", {}).get("tokenizer")
        if draft_tok != extra["tokenizer"] or draft_ckpt["model_cfg"]["vocab"] != ckpt["model_cfg"]["vocab"]:
            raise SystemExit(f"the draft must use the target's tokenizer: {draft_tok} vs {extra['tokenizer']}")
        draft = train_utils.load_model(draft_ckpt, device)
        draft.eval()

    chat = extra.get("sft", False)
    prompt = args.prompt if args.prompt is not None else input("You: " if chat else "Enter text: ")
    if chat:
        template = ChatTemplate(tokenizer)
        prompt_ids, stop_id = template.prompt([{"role": "user", "content": prompt}]), template.im_end
    else:
        prompt_ids, stop_id = tokenizer.encode(prompt).ids, None
    if args.seed is not None:
        torch.manual_seed(args.seed)

    decode = compiled_decoder(model)
    if args.draft is not None:
        verify, draft_decode = compiled_verifier(model), compiled_decoder(draft)
    for i in range(args.num_samples):
        tokens = torch.tensor([prompt_ids], device=device)
        stats, start = {}, time.time()
        if args.draft is not None:
            out = generate_speculative(model, decode, verify, draft, draft_decode, tokens, args.max_new_tokens,
                                       context, args.temperature, args.top_p, args.num_draft, stats, stop_id)
        else:
            out = generate(model, decode, tokens, args.max_new_tokens, context, args.temperature, args.top_p,
                           stop_id)
        new_ids = out[0, len(prompt_ids):].tolist()  # waits for the GPU, so the time below is complete
        seconds = time.time() - start
        if args.num_samples > 1:
            print(f"\n===== sample {i + 1} =====")
        # decode() drops special tokens, so a chat reply prints without its <|im_end|>
        print(tokenizer.decode(new_ids) if chat else prompt + tokenizer.decode(new_ids), flush=True)
        line = f"[{len(new_ids)} tokens in {seconds:.2f} s, {len(new_ids) / seconds:.0f} tok/s"
        if stats.get("rounds"):
            line += (f"; kept {stats['kept'] / (stats['rounds'] * args.num_draft):.0%} of draft tokens, "
                     f"{stats['kept'] / stats['rounds'] + 1:.2f} tokens per round")
        print(line + (", including compiling]" if i == 0 else "]"), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
