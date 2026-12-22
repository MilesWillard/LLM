"""Speed and memory profile of pure decoding: the one-token step sample.py and chat.py run in a loop.

The prompt pass, torch.compile and warmup all happen before anything is measured. The model is a real
checkpoint, and the step is sample.py's own compiled_decoder, so this follows any change you make there. Reports:

  speed    ms/token for the bare model step, then with each thing the real loops add around it (sampling,
           top-p, the stop check, chat.py's text decoding), step latency percentiles, early vs late in the window
  GPU      kernel time per step, by part of the model, next to the time it takes just to read the weights
  memory   weights, KV cache, what a decode step adds, and what the whole process takes on the card
  scaling  the same step at other batch sizes and cache lengths (--no-scaling skips it)

  python profile_decode.py runs/sft_v1 --out ../profiles/test
  python profile_decode.py runs/sft_v1 --dtype bf16 --out ...      # weights and cache cast to bf16 (speed only:
                                                                   # this doesn't check the outputs)
Needs CUDA. cloud/modal_profile_decode.py runs it on Modal.
"""
import argparse
import gzip
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch._dynamo.utils import counters
from torch.profiler import ProfilerActivity, profile

from llm import train_utils
from llm.config import device
from llm.paths import LLM_PATH
from sample import compiled_decoder, next_token

GB, MB = 1e9, 1e6
PROMPT = 32   # tokens in the cache before the first timed step
WARMUP = 30   # decode steps before timing: the first few compile and record the CUDA graph


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="a .pt file, or a run folder (uses its final.pt)")
    p.add_argument("--out", type=Path, required=True, help="output prefix: files are written as <out>_*.txt etc.")
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32", help="of the weights; fp32 is what sample.py uses. The KV cache is bf16 either way")
    p.add_argument("--steps", type=int, default=400, help="timed decode steps per repeat")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--profile-steps", type=int, default=20, help="decode steps under torch.profiler")
    p.add_argument("--no-scaling", action="store_true", help="skip the batch-size and cache-length runs")
    args = p.parse_args(argv)
    if args.checkpoint.is_dir():
        args.checkpoint = args.checkpoint / "final.pt"
    if not args.checkpoint.is_file():
        p.error(f"checkpoint not found: {args.checkpoint}")
    if device.type != "cuda":
        p.error("this needs a CUDA GPU")
    return args


def card_used():
    """Bytes in use on the whole card (this process, its CUDA context, and anything else running on it)."""
    free, total = torch.cuda.mem_get_info()
    return total - free


def start_decoding(model, batch, context):
    """Compile the decode step and fill the cache with a short prompt. Nothing here is timed."""
    model.setup_cache(batch, max_len=context)
    decode = compiled_decoder(model)
    ids = torch.randint(0, 50_000, (batch, PROMPT), device=device)
    model(ids, pos=torch.arange(PROMPT, device=device))  # like chat.py's append
    pos = torch.zeros(1, dtype=torch.long, device=device)
    # Its own tensor, not a slice of ids: a slice keeps the longer tensor's strides, which torch.compile guards
    # on, so the first sampled token would compile the step again in the middle of the measurements.
    new = torch.randint(0, 50_000, (batch, 1), device=device)
    for i in range(WARMUP):
        pos.fill_(PROMPT + i)
        decode(new, pos)
    torch.cuda.synchronize()
    return decode, new, pos


def graphs_compiled():
    return counters["stats"]["unique_graphs"]


def ms_per_step(loop, n, repeats):
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        loop(n)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) / n * 1e3)
    return times


# ------------------------------------------------------------------------------------------------ loops

def make_loops(decode, first, pos, context, tokenizer, stop_id):
    """The decode loop, from the bare model step up to what sample.py and chat.py do per token."""
    start = PROMPT

    def bare(n):
        for i in range(n):
            pos.fill_(start + i)
            decode(first, pos)

    def sampling(top_p, stop):
        """sample.generate()'s loop, without its prefill. Stop tokens are checked for but ignored,
        so every run has the same length."""
        def loop(n):
            tokens, new = first.new_zeros((1, start)), first
            for i in range(n):
                pos.fill_(start + i)
                logits = decode(new, pos)[0]
                new = next_token(logits, 0.8, top_p).view(1, 1)
                tokens = torch.cat((tokens, new), dim=1)
                if stop:
                    new.item() == stop_id
        return loop

    def chat(n):
        """chat.Conversation.reply()'s loop: the token goes to the CPU and back, and the reply so far is
        turned into text again after every token."""
        token, ids = int(first), []
        for i in range(n):
            pos.fill_(start + i)
            logits = decode(torch.tensor([[token]], device=device), pos)[0]
            token = int(next_token(logits, 0.8, 0.9))
            ids.append(token)
            tokenizer.decode(ids)

    return {"model step only": bare,
            "+ sampling (sample.py, base model)": sampling(None, False),
            "+ stop check (sample.py, chat model)": sampling(None, True),
            "+ top-p 0.9 (sample.py --top-p 0.9)": sampling(0.9, True),
            "chat.py's loop (top-p, text decoding)": chat}


# ------------------------------------------------------------------------------------------ GPU profile

def is_matmul(name):
    n = name.lower()
    return "splitkreduce" not in n and any(k in n for k in ("gemm", "gemv", "cutlass", "cublas", "nvjet", "xmma", "matmul", "dot_kernel"))


MATMULS = ("attention: QKV projection", "attention: scores (Q x cached K)", "attention: weights x cached V",
           "attention: output projection", "FFN: matmuls", "FFN: matmuls", "FFN: matmuls")


def profile_steps(loop, n, layers):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        loop(n)
        torch.cuda.synchronize()
    kernels = sorted((e for e in prof.events()
                      if e.device_type == torch.autograd.DeviceType.CUDA and e.self_device_time_total > 0
                      and not getattr(e, "is_user_annotation", False)),
                     key=lambda e: e.time_range.start)
    by_name, parts = {}, {}
    for e in kernels:
        us, count = by_name.get(e.name, (0, 0))
        by_name[e.name] = (us + e.self_device_time_total, count + 1)
    # A step has 7 matmuls per layer, in the order of MATMULS, then the output layer. If the profile shows
    # exactly that many, the k-th one can be named; otherwise they're reported together.
    # (cuBLAS sometimes splits a matmul and adds up the pieces in a second kernel, splitKreduce: that one
    # belongs to the matmul before it.)
    matmuls = [e for e in kernels if is_matmul(e.name)]
    named = len(matmuls) == n * (7 * layers + 1)
    k, matmul_part = 0, "all matmuls"
    for e in kernels:
        name = e.name.lower()
        if is_matmul(e.name):
            if named:
                matmul_part = "output layer (logits)" if k == 7 * layers else MATMULS[k % 7]
                k = (k + 1) % (7 * layers + 1)
            part = matmul_part
        elif "splitkreduce" in name:
            part = matmul_part
        elif "memcpy" in name or "memset" in name:
            part = "copies (memcpy / memset)"
        else:
            part = "everything else (norms, softmax, softplus, RoPE, cache writes)"
        parts[part] = parts.get(part, 0) + e.self_device_time_total
    per_step = lambda us: us / n / 1e3
    return prof, {"kernel_ms": per_step(sum(e.self_device_time_total for e in kernels)),
                  "kernels_per_step": len(kernels) / n,
                  "matmuls_per_step": len(matmuls) / n, "matmuls_named": named,
                  "parts_ms": {k: per_step(v) for k, v in sorted(parts.items(), key=lambda kv: -kv[1])},
                  "top_kernels": [(name, per_step(us), count / n) for name, (us, count) in
                                  sorted(by_name.items(), key=lambda kv: -kv[1][0])[:25]],
                  "one_step": [(e.name, e.self_device_time_total) for e in kernels[-(len(kernels) // n):]]}


def read_bandwidth():
    """Bytes/s this GPU reads from its own memory: sums over 4 GB, best of 10."""
    x = torch.ones(10**9, device=device)
    x.sum()
    best = float("inf")
    for _ in range(10):
        torch.cuda.synchronize()
        t = time.perf_counter()
        x.sum()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return x.numel() * x.element_size() / best


# ------------------------------------------------------------------------------------------------- main

@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = str(args.out)
    torch.manual_seed(0)
    torch.zeros(1, device=device)
    r = {"checkpoint": str(args.checkpoint), "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0),
         "torch": torch.__version__, "steps": args.steps, "repeats": args.repeats}

    # ---- load like sample.py, watching the memory ----
    mem = {"cuda_context": card_used() - torch.cuda.memory_reserved()}
    ckpt = train_utils.load_checkpoint(args.checkpoint, device)
    model = train_utils.load_model(ckpt, device)
    model.eval()
    extra = ckpt.get("extra", {})
    context = min(extra.get("context", 1024), model.max_context)
    tokenizer = Tokenizer.from_file(str(LLM_PATH / extra["tokenizer"])).compile()
    mem["allocated_with_ckpt"] = torch.cuda.memory_allocated()  # sample.py keeps `ckpt` alive; chat.py deletes it
    del ckpt
    if args.dtype == "bf16":
        model.to(torch.bfloat16)
    torch.cuda.empty_cache()
    mem["allocated_model"] = torch.cuda.memory_allocated()
    mem["weights"] = sum(p.numel() * p.element_size() for p in model.parameters())
    cfg = model.cfg
    r.update(params=sum(p.numel() for p in model.parameters()), context=context, layers=cfg.layers)
    print(f"{args.checkpoint}: {r['params'] / 1e6:.0f}M params, {args.dtype}, cache length {context}, "
          f"{r['gpu']}, torch {r['torch']}", flush=True)
    steps = min(args.steps, context - PROMPT - 1)

    # ---- compile and warm up (not measured) ----
    t = time.perf_counter()
    decode, new, pos = start_decoding(model, 1, context)
    print(f"compiled and warmed up in {time.perf_counter() - t:.0f} s (not part of the results)", flush=True)
    attn = model.blocks[0].attention
    mem["kv_cache"] = cfg.layers * sum(c.numel() * c.element_size() for c in (attn.cache_k, attn.cache_v))

    # ---- memory while decoding: only what the loop itself needs ----
    compiled = graphs_compiled()
    loops = make_loops(decode, new, pos, context, tokenizer, stop_id=-1)
    torch.cuda.empty_cache()  # give back what the prompt pass and compiling left behind
    torch.cuda.reset_peak_memory_stats()
    loops["+ stop check (sample.py, chat model)"](steps)
    torch.cuda.synchronize()
    mem["allocated"] = torch.cuda.memory_allocated()
    mem["peak_allocated"] = torch.cuda.max_memory_allocated()
    mem["peak_reserved"] = torch.cuda.max_memory_reserved()
    mem["card_used"] = card_used()
    r["memory"] = mem

    # ---- speed ----
    r["speed_ms"] = {}
    for name, loop in loops.items():
        loop(20)
        r["speed_ms"][name] = ms_per_step(loop, steps, args.repeats)
        print(f"  {name:<40} {statistics.median(r['speed_ms'][name]):.3f} ms/token", flush=True)
    # How long Python takes to launch a step, when it doesn't have to wait for the GPU
    launch = []
    for _ in range(20):
        torch.cuda.synchronize()
        t = time.perf_counter()
        loops["model step only"](2)
        launch.append((time.perf_counter() - t) / 2 * 1e3)
    torch.cuda.synchronize()
    r["cpu_launch_ms"] = statistics.median(launch)
    # Latency of single steps, early and late in the window
    lat = {}
    for where, first_pos in (("early", PROMPT), ("late", context - 201)):
        ts = []
        for i in range(200):
            t = time.perf_counter()
            pos.fill_(first_pos + i)
            decode(new, pos)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        q = statistics.quantiles(ts, n=100)
        lat[where] = {"p50": q[49], "p95": q[94], "p99": q[98], "max": max(ts)}
    r["latency_ms"] = lat

    # ---- where the GPU time goes ----
    prof, r["gpu_profile"] = profile_steps(loops["model step only"], args.profile_steps, cfg.layers)
    with open(f"{out}_profile.txt", "w") as f:
        f.write(f"GPU kernels over {args.profile_steps} decode steps, batch 1\n\n")
        f.write(prof.key_averages().table(sort_by="self_device_time_total", row_limit=40))
        f.write("\n\nThe last step, kernel by kernel (us):\n")
        f.writelines(f"{us:9.2f}  {name[:150]}\n" for name, us in r["gpu_profile"].pop("one_step"))
    trace = f"{out}_trace.json"
    prof.export_chrome_trace(trace)
    with open(trace, "rb") as src, gzip.open(trace + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    os.remove(trace)

    if graphs_compiled() != compiled:
        raise SystemExit("the decode step was compiled again during the measurements, so they aren't pure decoding")

    # ---- the floor set by memory bandwidth ----
    embed = model.embed.weights.numel() * model.embed.weights.element_size()  # a lookup reads one row of it
    r["bytes_read_per_step"] = mem["weights"] - embed + mem["kv_cache"]
    r["read_bandwidth"] = read_bandwidth()
    r["bandwidth_floor_ms"] = r["bytes_read_per_step"] / r["read_bandwidth"] * 1e3
    torch.cuda.empty_cache()

    # ---- scaling: a new cache shape needs a new compile, so these come last ----
    r["scaling"] = []
    if not args.no_scaling:
        for batch, length in ((1, context), (1, context // 2), (1, context // 4), (4, context), (16, context),
                              (64, context)):
            del decode, loops
            model.reset_cache(free=True)
            torch._dynamo.reset()
            torch.cuda.empty_cache()
            decode, new, pos = start_decoding(model, batch, length)
            loops = {"bare": make_loops(decode, new, pos, length, tokenizer, -1)["model step only"]}
            ms = statistics.median(ms_per_step(loops["bare"], min(steps, length - PROMPT - 1), args.repeats))
            cache = cfg.layers * sum(c.numel() * c.element_size() for c in (attn.cache_k, attn.cache_v))
            r["scaling"].append({"batch": batch, "cache_len": length, "ms": ms, "tok_per_s": batch / ms * 1e3,
                                 "kv_cache": cache})
            print(f"  batch {batch}, cache {length}: {ms:.3f} ms/step", flush=True)

    Path(f"{out}_summary.json").write_text(json.dumps(r, indent=2))
    summary = format_summary(r)
    Path(f"{out}_summary.txt").write_text(summary)
    print("\n" + summary, flush=True)
    return r


def format_summary(r):
    m, g = r["memory"], r["gpu_profile"]
    bare = statistics.median(r["speed_ms"]["model step only"])
    lines = [f"Decode profile: {r['checkpoint']} ({r['params'] / 1e6:.0f}M, {r['dtype']}) on {r['gpu']}",
             f"torch {r['torch']}, batch 1, cache length {r['context']}, {r['repeats']} x {r['steps']} steps; "
             "prefill, compile and warmup not included", "",
             "SPEED (median; min-max over repeats)"]
    for name, ts in r["speed_ms"].items():
        ms = statistics.median(ts)
        lines.append(f"  {name:<40} {ms:6.3f} ms/token  {1e3 / ms:6.0f} tok/s   ({min(ts):.3f}-{max(ts):.3f})")
    for where, q in r["latency_ms"].items():
        lines.append(f"  single steps, {where} in the window: p50 {q['p50']:.3f}, p95 {q['p95']:.3f}, "
                     f"p99 {q['p99']:.3f}, max {q['max']:.3f} ms")
    lines += [f"  Python launches a step in {r['cpu_launch_ms']:.3f} ms", "",
              "GPU TIME PER STEP",
              f"  kernels {g['kernel_ms']:.3f} ms = {g['kernel_ms'] / bare:.0%} of the step "
              f"({g['kernels_per_step']:.0f} kernels, {g['matmuls_per_step']:.0f} of them matmuls)"]
    lines += [f"  {ms:7.3f} ms  {ms / g['kernel_ms']:5.1%}  {part}" for part, ms in g["parts_ms"].items()]
    lines += [f"  reading the weights and cache once: {r['bytes_read_per_step'] / GB:.2f} GB at a measured "
              f"{r['read_bandwidth'] / 1e12:.2f} TB/s = {r['bandwidth_floor_ms']:.3f} ms "
              f"({r['bandwidth_floor_ms'] / bare:.0%} of the step)", "",
              "MEMORY",
              f"  peak allocated          {m['peak_allocated'] / GB:6.3f} GB",
              f"    weights               {m['weights'] / GB:6.3f} GB",
              f"    KV cache              {m['kv_cache'] / GB:6.3f} GB",
              f"    the rest              {(m['peak_allocated'] - m['weights'] - m['kv_cache']) / GB:6.3f} GB",
              f"  reserved by PyTorch     {m['peak_reserved'] / GB:6.3f} GB (includes the CUDA graph's own memory)",
              f"  whole process on card   {m['card_used'] / GB:6.3f} GB (with ~{m['cuda_context'] / GB:.2f} GB of CUDA context)"]
    if r["dtype"] == "fp32":
        lines.append(f"  sample.py also keeps the loaded checkpoint on the GPU: "
                     f"+{(m['allocated_with_ckpt'] - m['allocated_model']) / GB:.3f} GB")
    if r["scaling"]:
        lines += ["", "SCALING (model step only)", "  batch  cache len   ms/step     tok/s   KV cache"]
        lines += [f"  {s['batch']:5d}  {s['cache_len']:9d}  {s['ms']:8.3f}  {s['tok_per_s']:8.0f}   {s['kv_cache'] / MB:6.0f} MB"
                  for s in r["scaling"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
