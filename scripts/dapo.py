"""DAPO: reinforcement learning of a chat model on problems with checkable answers (Yu et al. 2025,
"DAPO: An Open-Source LLM Reinforcement Learning System at Scale").

  python dapo.py runs/sft_v1 --run-name dapo_v1                      # from runs/sft_v1/final.pt, GSM8K
  python dapo.py runs/sft_v1 --run-name dapo_arith3 --data arith3 --max-lr 1e-6   # any DAPOConfig field
  python dapo.py runs/sft_v1 --baseline 128 --data gsm8k,arith1,arith3   # pass rates only, no training

Each step:
 1. Rollouts (class Rollouts). Each problem gets group_size replies sampled at `temperature`, from a bf16 copy of
    the model that's refreshed after every update. rollout_batch replies decode together, one compiled step per
    token (sample.py's compiled_decoder). Every row has its own position in the KV cache, so when a reply ends at
    <|im_end|> or max_new_tokens, its row goes straight to the next one.
 2. Rewards (llm/rl_data.py): +1 if the reply's last number is the answer, -1 if not, and -1 if the reply never
    finished. Overlong shaping: a reply longer than max_new_tokens - overlong_buffer loses up to 1 more, linearly,
    reaching -1 at max_new_tokens.
 3. Dynamic sampling. A group whose replies are all right or all wrong has zero advantage everywhere, so it gives
    no gradient. Those groups are dropped and sampling continues until prompts_per_step groups are kept (or
    max_sample_factor times that many have been sampled).
 4. Advantage of a reply = (reward - group mean) / group std, the same for every token of the reply.
 5. Old log-probs: one no-grad pass over the kept replies with the current weights (the sampling policy).
 6. updates_per_step optimizer steps, each on a random mini-batch of the kept replies, with the clipped
    surrogate loss  -min(r A, clip(r, 1 - clip_low, 1 + clip_high) A),  r = pi(token) / pi_old(token).
    Clip-higher: clip_high > clip_low lets unlikely tokens gain probability, which keeps entropy from collapsing.
    Token-level loss: the sum over every reply token in the mini-batch divided by their number, so long replies
    count per token, not per reply. No KL penalty and no reference model.

Every eval_interval steps, eval_prompts fixed test problems get group_size replies each: mean accuracy (pass@1),
pass@G, mean reply length and the share of replies that hit max_new_tokens.

Writes runs/<name>/: config.json, train_steps.csv, eval.csv, eval_samples.jsonl (a few eval replies at every
eval), latest.pt (an export at every eval, removed at the end), final.pt (a chat export, like sft.py's),
dapo.png, DONE.
"""
import argparse
import copy
import json
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sample.py
from sample import compiled_decoder, next_token  # noqa: E402

from llm import train_utils  # noqa: E402
from llm.config import DAPOConfig, device, dt, use_bf16  # noqa: E402
from llm.paths import LLM_PATH, RUNS_PATH  # noqa: E402
from llm.rl_data import ProblemSampler, RLSplit, is_correct  # noqa: E402
from llm.sft_data import IGNORE, ChatTemplate  # noqa: E402
from llm.train_utils import CSVLogger  # noqa: E402

EVAL_SAMPLES = 4      # eval problems whose first reply goes to eval_samples.jsonl
REFILL_EVERY = 8      # decode steps between checks for finished replies (each check is a GPU sync)
TAIL_BATCH = 128      # once no more than this many replies are left, they move to a batch of this size
PREFILL_BATCH = 32    # prompts per prefill
MAX_PROBLEMS = 256    # problems per Rollouts.sample call in eval and baseline (their prompts' K/V stay on the GPU)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("init", type=Path, help="chat checkpoint to start from, or a run folder (uses its final.pt)")
    parser.add_argument("--run-name", help="name of the new folder in runs/")
    parser.add_argument("--baseline", type=int, default=None, metavar="GROUPS",
                        help="only measure pass rates on GROUPS training problems of each dataset in --data "
                             "(comma-separated), then exit")
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile (quick tests on CPU)")
    for f in fields(DAPOConfig):
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=f.type, default=None)
    args = parser.parse_args()
    if args.init.is_dir():
        args.init = args.init / "final.pt"
    if not args.init.is_file():
        parser.error(f"checkpoint not found: {args.init}")
    if args.baseline is None:
        if args.run_name is None:
            parser.error("--run-name is required (or --baseline)")
        if (RUNS_PATH / args.run_name).exists():
            parser.error(f"runs/{args.run_name} already exists. Pick a different --run-name.")
    return args


# ------------------------------------------------------------------------------------------ rollouts

class Rollouts:
    """Samples replies from a copy of the model in bf16 (if the GPU trains in bf16), which has its own KV cache and
    compiled decode step. Call sync() after every update of the model.

    Rows are reused: `batch` replies decode at once, and a row whose reply has ended gets the next one, so rows don't
    sit idle until the longest reply is done. At the end, when at most TAIL_BATCH replies are left, they move to a
    smaller batch with its own cache. The two batch shapes compile once each, and cache_len must stay the same for the
    whole run: a new cache would be allocated under the captured CUDA graph."""

    def __init__(self, model, cache_len, cfg, ctx, compile=True):
        self.source, self.cache_len, self.cfg, self.ctx = model, cache_len, cfg, ctx
        self.main = copy.deepcopy(model).to(torch.bfloat16 if use_bf16 else dt).requires_grad_(False)
        # The same weights (shared, not copied), with a cache of its own
        self.tail = copy.deepcopy(self.main, {id(t): t for t in [*self.main.parameters(), *self.main.buffers()]})

        def decoder(m):
            return compiled_decoder(m) if compile else lambda tokens, pos: m(tokens, pos=pos)[:, -1, :]
        self.decode_main, self.decode_tail = decoder(self.main), decoder(self.tail)

    @torch.no_grad()
    def sync(self):
        """Copy the model's current weights in. In place, so the CUDA graphs see them."""
        torch._foreach_copy_(list(self.main.parameters()), list(self.source.parameters()))

    def prefill(self, prompts):
        """One pass over each prompt, padded on the right (attention is causal, so the padding changes nothing before
        it). Returns every layer's K and V, the logits after each prompt, and the prompt lengths."""
        n, width = len(prompts), max(map(len, prompts))
        x = torch.tensor([p + [self.ctx.pad_id] * (width - len(p)) for p in prompts], device=device)
        lengths = torch.tensor([len(p) for p in prompts], device=device)
        attns = [block.attention for block in self.main.blocks]
        caches = [(a.cache_k, a.cache_v) for a in attns]
        saved = [tuple(c.new_empty((n, c.shape[1], width, c.shape[3])) for c in kv) for kv in caches]
        logits = []
        try:
            for j in range(0, n, PREFILL_BATCH):
                part = slice(j, j + PREFILL_BATCH)
                for a, (k, v) in zip(attns, saved):
                    a.cache_k, a.cache_v = k[part], v[part]  # the prefill writes here instead of the real cache
                out = self.main(x[part])
                logits.append(out[torch.arange(len(out), device=device), lengths[part] - 1])
        finally:
            for a, (k, v) in zip(attns, caches):
                a.cache_k, a.cache_v = k, v
        return saved, torch.cat(logits), lengths

    @torch.inference_mode()
    def sample(self, prompts):
        """group_size replies to each of `prompts` (token lists of any lengths). Returns, on the CPU: replies
        (N, max_new_tokens) with rows i*G..(i+1)*G-1 for prompt i, each reply's length (through its <|im_end|>, or
        max_new_tokens), and whether it finished."""
        cfg, G, n_new, B = self.cfg, self.cfg.group_size, self.cfg.max_new_tokens, self.cfg.rollout_batch
        N = len(prompts) * G
        assert max(map(len, prompts)) + n_new <= self.cache_len
        # Row N of these collects what idle rows write
        replies = torch.full((N + 1, n_new), self.ctx.pad_id, device=device)
        lengths = torch.full((N + 1,), n_new, device=device)
        done = torch.zeros(N + 1, dtype=torch.bool, device=device)
        # What each row of the batch is doing:
        reply = torch.full((B,), N, device=device)               # the reply it's writing (N: none, it's idle)
        t = torch.zeros(B, dtype=torch.long, device=device)      # its newest token's index in the reply
        pos = torch.zeros((B, 1), dtype=torch.long, device=device)  # that token's position in the cache
        new = torch.zeros((B, 1), dtype=torch.long, device=device)  # that token
        decode, in_tail, started = self.decode_main, False, 0

        def record(rows=slice(None)):
            """Store these rows' newest tokens, and free the rows whose reply just ended."""
            r, i, token = reply[rows], t[rows], new[rows, 0]
            replies[r, i] = token
            stop = token == self.ctx.im_end
            end = stop | (i == n_new - 1)
            lengths[torch.where(end, r, N)] = torch.where(end, i + 1, n_new)
            done[torch.where(stop, r, N)] = True
            reply[rows] = torch.where(end, N, r)
            pos[rows] = pos[rows].masked_fill(end[:, None], 0)  # an idle row attends to few tokens

        self.main.setup_cache(B, max_len=self.cache_len)
        try:
            saved, prompt_logits, prompt_lengths = self.prefill(prompts)
            width = saved[0][0].shape[2]
            while True:
                idle = (reply == N).nonzero()[:, 0]  # the GPU -> CPU sync
                if started < N and len(idle):
                    rows = idle[:N - started]
                    r = torch.arange(started, started + len(rows), device=device)
                    started += len(rows)
                    p = r // G
                    for block, (k, v) in zip(self.main.blocks, saved):
                        block.attention.cache_k[rows, :, :width] = k[p]
                        block.attention.cache_v[rows, :, :width] = v[p]
                    reply[rows], t[rows], pos[rows] = r, 0, prompt_lengths[p][:, None]
                    new[rows] = next_token(prompt_logits[p], cfg.temperature, None)
                    record(rows)
                elif len(idle) == B:
                    break
                elif not in_tail and len(reply) - len(idle) <= TAIL_BATCH < B:
                    self.tail.setup_cache(TAIL_BATCH, max_len=self.cache_len)
                    rows = (reply == N).long().argsort(stable=True)[:TAIL_BATCH]  # the unfinished ones first
                    for a, b in zip(self.main.blocks, self.tail.blocks):
                        b.attention.cache_k.copy_(a.attention.cache_k[rows])
                        b.attention.cache_v.copy_(a.attention.cache_v[rows])
                    reply, t, pos, new = reply[rows], t[rows], pos[rows], new[rows]
                    decode, in_tail, B = self.decode_tail, True, TAIL_BATCH
                for _ in range(REFILL_EVERY):
                    new.copy_(next_token(decode(new, pos), cfg.temperature, None))
                    t.add_(1).clamp_(max=n_new - 1)  # the clamps are for idle rows, which keep counting
                    pos.add_(1).clamp_(max=self.cache_len - 1)
                    record()
        finally:
            self.main.reset_cache(free=False)
            self.tail.reset_cache(free=False)
        return replies[:N].cpu(), lengths[:N].cpu(), done[:N].cpu()


def score(replies, lengths, done, answer, tokenizer, cfg):
    """Rewards and correctness of one group's replies, and their text."""
    texts, rewards, correct = [], [], []
    soft_start = cfg.max_new_tokens - cfg.overlong_buffer
    for reply, n, finished in zip(replies.tolist(), lengths.tolist(), done.tolist()):
        text = tokenizer.decode(reply[:n])  # drops the special <|im_end|>
        ok = finished and is_correct(text, answer)
        overlong = min(0.0, (soft_start - n) / cfg.overlong_buffer)  # 0 up to soft_start, -1 at max_new_tokens
        texts.append(text)
        correct.append(ok)
        rewards.append((1.0 if ok else -1.0) + overlong)
    return texts, torch.tensor(rewards), torch.tensor(correct)


def sample_groups(rollouts, sampler, split, n_groups, keep_rate, cfg, ctx):
    """Roll out problems until n_groups groups with mixed results are kept, or max_sample_factor * n_groups
    groups have been sampled. keep_rate, the share of groups kept last time, sets how many to sample at once.
    A round always runs to its end: stopping early would favour groups with short replies.
    Returns the kept groups and stats over every sampled group."""
    kept, stats = [], {"sampled": 0, "kept": 0, "correct": 0, "reward": 0.0, "length": 0, "truncated": 0, "replies": 0}
    G, limit = cfg.group_size, int(cfg.max_sample_factor * n_groups)
    while len(kept) < n_groups and stats["sampled"] < limit:
        want = 1.1 * (n_groups - len(kept)) / max(keep_rate, 1e-3)
        n = min(max(int(want), cfg.rollout_batch // G), limit - stats["sampled"])  # at least a full batch
        problems = sampler.next(n)
        replies, lengths, done = rollouts.sample([split.prompts[i] for i in problems])
        for j, i in enumerate(problems):
            rows = slice(j * G, (j + 1) * G)
            _, rewards, correct = score(replies[rows], lengths[rows], done[rows], split.answers[i],
                                        ctx.tokenizer, cfg)
            stats["sampled"] += 1
            stats["correct"] += int(correct.sum())
            stats["reward"] += float(rewards.sum())
            stats["length"] += int(lengths[rows].sum())
            stats["truncated"] += int((~done[rows]).sum())
            stats["replies"] += G
            if 0 < int(correct.sum()) < G:
                stats["kept"] += 1
                kept.append({"prompt": split.prompts[i], "replies": replies[rows], "lengths": lengths[rows],
                             "rewards": rewards})
        keep_rate = stats["kept"] / stats["sampled"]
    return kept[:n_groups], stats


# ----------------------------------------------------------------------------------------- training

def bucket(n):
    """Padded width for rows of n tokens (inputs, so n - 1 of them): a power of two from 128, which keeps the
    number of shapes torch.compile sees small."""
    return max(128, 1 << (n - 2).bit_length())


def build_batch(groups, pad_id):
    """Kept groups -> inputs (N, W), targets (N, W) with IGNORE on the prompt and padding, advantages (N,)."""
    rows, adv = [], []
    for g in groups:
        r = g["rewards"]
        adv.append((r - r.mean()) / (r.std() + 1e-6))
        for reply, n in zip(g["replies"].tolist(), g["lengths"].tolist()):
            rows.append((g["prompt"] + reply[:n], len(g["prompt"])))
    width = bucket(max(len(t) for t, _ in rows))
    x = np.full((len(rows), width + 1), pad_id, dtype=np.int64)
    learn = np.zeros((len(rows), width + 1), dtype=bool)
    for b, (t, p) in enumerate(rows):
        x[b, :len(t)] = t
        learn[b, p:len(t)] = True
    x, learn = torch.from_numpy(x), torch.from_numpy(learn)
    targets = torch.where(learn[:, 1:], x[:, 1:], IGNORE)
    return x[:, :-1].to(device), targets.to(device), torch.cat(adv).to(device)


def token_logps(model, x, targets):
    """log pi(target) at every position, 0 where the target is IGNORE."""
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(x)
    return -F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="none").view(targets.shape)


@torch.no_grad()
def old_logps_and_entropy(model, x, targets, micro_batch):
    """The sampling policy's log-probs of every reply token, and the mean entropy of its next-token distribution
    over the reply tokens (the number to watch for entropy collapse)."""
    out, ent_sum = [], 0.0
    for j in range(0, x.shape[0], micro_batch):
        xb, yb = x[j:j + micro_batch], targets[j:j + micro_batch]
        out.append(token_logps(model, xb, yb))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logp = torch.log_softmax(model(xb).float(), dim=-1)
        ent_sum += ((-(logp.exp() * logp).sum(-1)) * (yb != IGNORE)).sum()
    return torch.cat(out), float(ent_sum / (targets != IGNORE).sum())


def train_on(model, optimizer, x, targets, adv, cfg, gen):
    """updates_per_step optimizer steps on mini-batches of the kept replies. Returns mean grad norm and the
    share of tokens whose ratio was clipped."""
    old, entropy = old_logps_and_entropy(model, x, targets, cfg.micro_batch)
    micro = torch.randperm(x.shape[0], generator=gen).split(cfg.micro_batch)  # whole micro-batches...
    updates = np.array_split(np.arange(len(micro)), min(cfg.updates_per_step, len(micro)))  # ...per update
    grad_norms, clipped, tokens = [], 0, 0
    for update in updates:
        idx = [micro[k].to(device) for k in update]
        n_tok = sum((targets[i] != IGNORE).sum() for i in idx)  # token-level: one denominator per update
        for i in idx:
            mask = targets[i] != IGNORE
            ratio = torch.exp(token_logps(model, x[i], targets[i]) - old[i])
            a = adv[i][:, None]
            unclipped, clip = ratio * a, ratio.clamp(1 - cfg.clip_low, 1 + cfg.clip_high) * a
            loss = -(torch.minimum(unclipped, clip) * mask).sum() / n_tok
            loss.backward()
            clipped += ((clip < unclipped) & mask).sum().item()
        tokens += int(n_tok)
        grad_norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
        optimizer.step()
        model.zero_grad(set_to_none=True)
    return {"entropy": entropy, "grad_norm": sum(grad_norms) / len(grad_norms), "clip_frac": clipped / tokens,
            "reply_tokens": tokens}


# ------------------------------------------------------------------------------------------- eval

def evaluate(rollouts, split, problems, cfg, ctx):
    """group_size replies to each test problem in `problems`."""
    tokenizer, G = ctx.tokenizer, cfg.group_size
    correct, passed, length, truncated, samples = 0, 0, 0, 0, []
    for start in range(0, len(problems), MAX_PROBLEMS):
        part = problems[start:start + MAX_PROBLEMS]
        replies, lengths, done = rollouts.sample([split.prompts[i] for i in part])
        for j, i in enumerate(part):
            rows = slice(j * G, (j + 1) * G)
            texts, _, ok = score(replies[rows], lengths[rows], done[rows], split.answers[i], tokenizer, cfg)
            correct += int(ok.sum())
            passed += int(ok.any())
            length += int(lengths[rows].sum())
            truncated += int((~done[rows]).sum())
            if len(samples) < EVAL_SAMPLES:
                samples.append({"question": split.questions[i], "answer": split.answers[i], "reply": texts[0],
                                "correct": bool(ok[0])})
    n = len(problems) * G
    return {"accuracy": correct / n, f"pass_at_{G}": passed / len(problems), "reply_len": length / n,
            "truncated": truncated / n}, samples


def plot(run_dir):
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        with open(run_dir / name) as f:
            return list(csv.DictReader(f))
    train, ev = read("train_steps.csv"), read("eval.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    s = [int(r["step"]) for r in train]
    ax[0].plot(s, [float(r["accuracy"]) for r in train], label="train (sampled groups)", alpha=0.6)
    ax[0].plot([int(r["step"]) for r in ev], [float(r["accuracy"]) for r in ev], "o-", label="test")
    ax[0].set_title("accuracy (pass@1)")
    ax[1].plot(s, [float(r["reply_len"]) for r in train])
    ax[1].set_title("mean reply length (tokens)")
    ax[2].plot(s, [float(r["entropy"]) for r in train])
    ax[2].set_title("entropy of kept replies (nats/token)")
    for a in ax:
        a.set_xlabel("step")
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "dapo.png", dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- main

def main():
    args = parse_args()
    cfg = replace(DAPOConfig(), **{k: v for k, v in vars(args).items() if k in {f.name for f in fields(DAPOConfig)}
                                   and v is not None})
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    ckpt = train_utils.load_checkpoint(args.init, device)
    extra = ckpt.get("extra", {})
    assert extra.get("sft"), "start from a chat model (sft.py, dpo.py or dapo.py output)"
    tokenizer = Tokenizer.from_file(str(LLM_PATH / extra["tokenizer"])).compile()
    template = ChatTemplate(tokenizer)
    model = train_utils.load_model(ckpt, device).to(dtype=dt)
    del ckpt
    context = min(extra.get("context", 1024), model.max_context)
    max_prompt = context - cfg.max_new_tokens
    ctx = SimpleNamespace(context=context, im_end=template.im_end, pad_id=template.eot, tokenizer=tokenizer)

    def make_rollouts(*splits):
        """The cache fits the longest prompt of these splits plus a full reply."""
        longest = max(len(p) for s in splits for p in s.prompts)
        return Rollouts(model, min(-(-(longest + cfg.max_new_tokens) // 128) * 128, context), cfg, ctx,
                        compile=not args.no_compile)
    train_model = model if args.no_compile else torch.compile(model)

    # ---- baseline: pass rates only ----
    if args.baseline is not None:
        splits = {name: RLSplit(name, "train", template, max_prompt) for name in cfg.data.split(",")}
        rollouts = make_rollouts(*splits.values())
        for name, split in splits.items():
            sampler = ProblemSampler(split, cfg.seed)
            t0 = time.time()
            stats = {"sampled": 0, "correct": 0, "mixed": 0, "all_right": 0, "length": 0, "truncated": 0}
            example = None
            while stats["sampled"] < args.baseline:
                problems = sampler.next(min(args.baseline - stats["sampled"], MAX_PROBLEMS))
                replies, lengths, done = rollouts.sample([split.prompts[i] for i in problems])
                for j, i in enumerate(problems):
                    rows = slice(j * cfg.group_size, (j + 1) * cfg.group_size)
                    texts, _, ok = score(replies[rows], lengths[rows], done[rows], split.answers[i], tokenizer, cfg)
                    stats["sampled"] += 1
                    stats["correct"] += int(ok.sum())
                    stats["mixed"] += int(0 < ok.sum() < cfg.group_size)
                    stats["all_right"] += int(ok.all())
                    stats["length"] += int(lengths[rows].sum())
                    stats["truncated"] += int((~done[rows]).sum())
                    if example is None or (ok.any() and not example[2]):
                        example = (split.questions[i], texts[int(ok.int().argmax())], bool(ok.any()), split.answers[i])
            n, r = stats["sampled"], stats["sampled"] * cfg.group_size
            seconds = time.time() - t0
            print(json.dumps({"data": name, "groups": n, "accuracy": stats["correct"] / r,
                              "mixed_groups": stats["mixed"] / n, "all_right": stats["all_right"] / n,
                              "all_wrong": 1 - (stats["mixed"] + stats["all_right"]) / n,
                              "reply_len": stats["length"] / r, "truncated": stats["truncated"] / r,
                              "reply_tok_per_s": round(stats["length"] / seconds), "seconds": round(seconds, 1)}),
                  flush=True)
            print(f"  example ({'correct' if example[2] else 'wrong'}, answer {example[3]:g}): "
                  f"Q: {example[0]!r}\n  A: {example[1]!r}", flush=True)
        return

    # ---- data ----
    train = RLSplit(cfg.data, "train", template, max_prompt)
    test = RLSplit(cfg.data, "test", template, max_prompt)
    sampler = ProblemSampler(train, cfg.seed)
    n_eval = min(cfg.eval_prompts, len(test))
    eval_problems = ProblemSampler(test, cfg.seed).next(n_eval)
    rollouts = make_rollouts(train, test)
    print(f"{cfg.data}: {len(train):,} train problems ({train.dropped} prompts over {max_prompt} tokens dropped), {n_eval} test problems for eval",
          flush=True)

    optimizer = train_utils.build_optimizer(model, cfg)

    # ---- run folder ----
    run_dir = RUNS_PATH / args.run_name
    run_dir.mkdir(parents=True)
    init = args.init.resolve()
    config = {"run_name": run_dir.name, "mode": "dapo",
              "init_from": str(init.relative_to(LLM_PATH) if init.is_relative_to(LLM_PATH) else init),
              "model_cfg": asdict(model.cfg), "dapo_cfg": asdict(cfg), "train_problems": len(train),
              "eval_problems": n_eval, "device": str(device), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config, indent=2), flush=True)

    G = cfg.group_size
    train_log = CSVLogger(run_dir / "train_steps.csv",
                          ["step", "groups_sampled", "groups_kept", "accuracy", "reward", "reply_len", "truncated",
                           "entropy", "clip_frac", "grad_norm", "lr", "reply_tokens", "rollout_s", "train_s"],
                          flush_every=1)
    eval_log = CSVLogger(run_dir / "eval.csv", ["step", "accuracy", f"pass_at_{G}", "reply_len", "truncated",
                                                "wall_time_s"], flush_every=1)
    samples_file = open(run_dir / "eval_samples.jsonl", "w")
    t_start, step, last_eval = time.time(), 0, None

    def run_eval():
        nonlocal last_eval
        last_eval, samples = evaluate(rollouts, test, eval_problems, cfg, ctx)
        eval_log.log(step=step, wall_time_s=time.time() - t_start, **last_eval)
        for s in samples:
            samples_file.write(json.dumps({"step": step, **s}) + "\n")
        samples_file.flush()
        print(f"[eval] step {step} | " + " | ".join(f"{k} {v:.3f}" for k, v in last_eval.items()), flush=True)
        if 0 < step < cfg.steps:  # an export of the latest weights, so a run that's cut short keeps them
            train_utils.save_checkpoint(run_dir / "latest.pt", model, extra=export_extra())

    def export_extra():
        return {"init_from": config["init_from"], "tokenizer": extra["tokenizer"], "context": context,
                "sft": True, "dapo": True, "data": cfg.data, "step": step, "eval": last_eval}

    # ---- training loop ----
    run_eval()
    keep_rate = 1 / cfg.max_sample_factor  # the first step samples as many groups as it's allowed to
    try:
        while step < cfg.steps:
            t0 = time.time()
            groups, s = sample_groups(rollouts, sampler, train, cfg.prompts_per_step, keep_rate, cfg, ctx)
            keep_rate = s["kept"] / s["sampled"]
            t1 = time.time()
            lr = cfg.max_lr * min(1.0, (step + 1) / cfg.warmup_steps)
            optimizer.set_lr(lr)
            out = {"entropy": float("nan"), "grad_norm": float("nan"), "clip_frac": float("nan"), "reply_tokens": 0}
            if groups:
                x, targets, adv = build_batch(groups, template.eot)
                out = train_on(train_model, optimizer, x, targets, adv, cfg, gen)
                rollouts.sync()
            step += 1
            r = s["replies"]
            train_log.log(step=step, groups_sampled=s["sampled"], groups_kept=len(groups),
                          accuracy=s["correct"] / r, reward=s["reward"] / r, reply_len=s["length"] / r,
                          truncated=s["truncated"] / r, lr=lr, rollout_s=t1 - t0, train_s=time.time() - t1, **out)
            print(f"step {step} | kept {len(groups)}/{s['sampled']} groups | acc {s['correct'] / r:.3f} | "
                  f"reward {s['reward'] / r:+.3f} | len {s['length'] / r:.0f} | entropy {out['entropy']:.3f} | "
                  f"clip {out['clip_frac']:.4f} | rollout {t1 - t0:.0f}s train {time.time() - t1:.0f}s", flush=True)
            if not groups:
                print("WARNING: no group had mixed results; nothing to learn from this step", flush=True)
            if step % cfg.eval_interval == 0 or step == cfg.steps:
                run_eval()
    finally:
        train_log.close()
        eval_log.close()
        samples_file.close()

    # ---- finish ----
    train_utils.save_checkpoint(run_dir / "final.pt", model, extra=export_extra())
    (run_dir / "latest.pt").unlink(missing_ok=True)
    plot(run_dir)
    with open(run_dir / "DONE", "w") as f:
        f.write(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')} after {time.time() - t_start:.0f}s, "
                f"test accuracy {last_eval['accuracy']:.3f}\n")
    print(f"done. test accuracy {last_eval['accuracy']:.3f}. run folder: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
