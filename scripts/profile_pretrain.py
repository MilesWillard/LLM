"""Speed and memory profile of real pretraining steps.

Runs the same training step as pretrain.py (same data sampling, bf16 autocast, compiled model with the
loss inside, gradient accumulation, grad clipping, Muon + AdamW) on real token shards, and reports:

  speed   time per optimizer step, tokens/s, achieved TFLOP/s, GPU busy fraction,
          a GPU-time breakdown by kernel type (torch.profiler), and the time of the extras a full
          run adds (compile + autotune, evaluation, checkpoint saves) -> estimated full-run wall time
  memory  peak allocated / reserved, split into weights, grads, optimizer state (Muon + AdamW) and the rest (activations),
          for training and for evaluation, plus a memory snapshot you can open at pytorch.org/memory_viz

Runs anywhere pretrain.py runs (the RTX 5070 too); modal_profile.py runs it on Modal.

  python profile_pretrain.py --out ../profiles/test                       # TrainConfig defaults
  python profile_pretrain.py --context 2048 --batch-size 2 --accumulation-steps 50 --out ...
  python profile_pretrain.py --memory-limit-gb 12 --out ...               # behave like a 12 GB card

TrainConfig and the device and dtype settings come from llm/config.py, the same place pretrain.py gets
them, so the defaults always match your real runs.
"""
import argparse
import gzip
import json
import math
import os
import shutil
import statistics
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function
from tokenizers import Tokenizer

from llm import data, train_utils
from llm.config import PRESETS, TrainConfig, device, dt, use_bf16  # same settings as a real run
from llm.model import Transformer


# ---------------------------------------------------------------------------------------------- args

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="output prefix: files are written as <out>_*.txt etc.")
    p.add_argument("--preset", choices=sorted(PRESETS), default="gpt2_small")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--memory-limit-gb", type=float, default=None,
                   help="cap this process's GPU memory (e.g. 12 for an RTX 5070). Off by default.")
    p.add_argument("--warmup-steps", type=int, default=3, help="optimizer steps before timing (compile, autotune)")
    p.add_argument("--timed-steps", type=int, default=10, help="optimizer steps that are timed")
    p.add_argument("--profile-steps", type=int, default=1, help="optimizer steps under torch.profiler")
    p.add_argument("--no-trace", action="store_true", help="skip the Chrome/Perfetto trace file")
    p.add_argument("--no-memory-snapshot", action="store_true", help="skip the memory_viz snapshot")
    p.add_argument("--no-eval", action="store_true", help="skip timing evaluate()")
    p.add_argument("--dynamo-logs", action="store_true",
                   help="print torch.compile recompiles and graph breaks (with reasons) into the log")
    p.add_argument("--eval-first", action="store_true",
                   help="run evaluate() on the val and train-eval sets before the first step, like pretrain.py does")
    p.add_argument("--no-ckpt", action="store_true", help="skip timing a checkpoint save")
    p.add_argument("--rows", type=int, default=40, help="kernels listed in the profile table")
    # Every TrainConfig field can be overridden, exactly like `pretrain.py new`
    for f in fields(TrainConfig):
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=f.type, default=None)
    args = p.parse_args(argv)
    cfg = replace(TrainConfig(), **{f.name: getattr(args, f.name) for f in fields(TrainConfig)
                                    if getattr(args, f.name) is not None})
    return args, cfg


# ------------------------------------------------------------------------------------- training step

def make_train_step(model, optimizer, sources, cfg):
    """One optimizer step, written the same way as the loop in pretrain.py.
    (record_function labels only show up in the profiler trace; they cost nothing otherwise.)"""
    lr = cfg.max_lr  # a stable-phase learning rate; the value doesn't change the speed

    def step():
        loss_val = 0.0
        for _ in range(cfg.accumulation_steps):
            with record_function("data.token_batches"):
                inpts, tgts = data.mixture_batches(sources, cfg.context, cfg.batch_size, device)
            with record_function("forward+loss"):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss = model(inpts, tgts) / cfg.accumulation_steps
            with record_function("backward"):
                loss.backward()
            loss_val += loss.detach()
        with record_function("clip+optimizer"):
            optimizer.set_lr(lr)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            optimizer.step()
            model.zero_grad(set_to_none=True)
        return loss_val.item(), grad_norm

    return step


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


# ------------------------------------------------------------------------------------------- helpers

GB = 1e9


def kernel_category(name):
    """Rough grouping of GPU kernels by what they do (the names come from the profiler)."""
    n = name.lower()
    if any(k in n for k in ("forward_kernel", "backward_kernel", "backward_dq_kernel")):
        return "flash attention (your Triton kernels)"
    if any(k in n for k in ("gemm", "nvjet", "cutlass", "cublas", "xmma", "matmul", "sm90", "sm100", "sm120")):
        return "matmuls (cuBLAS)"
    if "memcpy" in n or "memset" in n:
        return "memcpy / memset"
    if "multi_tensor" in n or "foreach" in n:
        return "AdamW + grad-norm (foreach kernels)"
    if any(k in n for k in ("log_softmax", "nll_loss", "cross_entropy", "logsumexp")):
        return "loss (compiled cross-entropy)"
    if "index" in n or "scatter" in n or "embedding" in n:
        return "embedding / indexing"
    if n.startswith("triton_"):
        return "other fused ops from torch.compile (norms, activations, adds)"
    if "elementwise_kernel" in n:
        return "eager elementwise (grad accumulation into .grad, loss sum)"
    return "other"


ANNOTATIONS = ("data.token_batches", "forward+loss", "backward", "clip+optimizer")


def is_kernel(e):
    """GPU kernels and copies only. The profiler also puts record_function ranges and ops like
    Optimizer.step on the GPU timeline; those span many kernels and would be counted twice."""
    if e.device_type != torch.autograd.DeviceType.CUDA or e.self_device_time_total <= 0:
        return False
    if getattr(e, "is_user_annotation", False) or e.key in ANNOTATIONS:
        return False
    return not (e.key.startswith("Optimizer.") or e.key.startswith("ProfilerStep"))


def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def mem_stats():
    if device.type != "cuda":
        return {}
    return {"peak_allocated_gb": torch.cuda.max_memory_allocated() / GB,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB,
            "allocated_now_gb": torch.cuda.memory_allocated() / GB}


def flops_per_token(model_cfg, n_params, context):
    """PaLM-style estimate: 6 FLOPs per parameter per token (forward + backward), plus attention scores
    and values. Causal attention only does half the score/value work, hence 6 rather than 12 * L * d * T.
    The embedding counts as a parameter because the tied output layer is a real matmul."""
    return 6 * n_params + 6 * model_cfg.layers * model_cfg.dim * context


# ---------------------------------------------------------------------------------------------- main

def main(argv=None):
    args, cfg = parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = str(args.out)
    report = {"preset": args.preset, "train_cfg": asdict(cfg), "compiled": not args.no_compile,
              "device": str(device), "dtype": str(dt), "bf16_autocast": use_bf16,
              "torch": torch.__version__}
    on_cuda = device.type == "cuda"
    if on_cuda:
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = props.name
        report["gpu_memory_gb"] = props.total_memory / GB
        if args.memory_limit_gb:
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_limit_gb * GB / props.total_memory))
        report["memory_limit_gb"] = args.memory_limit_gb
    print(f"device {device} ({report.get('gpu', '')}), torch {torch.__version__}", flush=True)

    torch.manual_seed(cfg.seed)
    # vocab from the tokenizer, like `pretrain.py new` (a copy, so PRESETS itself isn't changed)
    model_cfg = replace(PRESETS[args.preset], vocab=Tokenizer.from_file(str(data.tokenizer_path(cfg.tokenizer))).compile().get_vocab_size())

    # ---- data: exactly what pretrain.py loads ----
    sources = data.load_mixture(cfg.mixture, cfg.tokenizer)
    # pretrain.py evaluates each dataset of a mixture separately; one concatenated set costs the same time
    vals = [data.get_seqs(s.val, cfg.val_eval_seqs, cfg.context, device) for s in sources]
    trs = [data.get_seqs(s.train, cfg.train_eval_seqs, cfg.context, device) for s in sources]
    val_in, val_tgt = torch.cat([v[0] for v in vals]), torch.cat([v[1] for v in vals])
    tr_in, tr_tgt = torch.cat([t[0] for t in trs]), torch.cat([t[1] for t in trs])
    report["train_shards"] = sum(len(s.train) for s in sources)
    report["train_tokens"] = sum(s.train_tokens for s in sources)

    # CPU cost of building one micro-batch on its own (no GPU copy, so no waiting on the GPU)
    t = time.perf_counter()
    for _ in range(200):
        data.mixture_batches(sources, cfg.context, cfg.batch_size, "cpu")
    report["cpu_batch_build_ms"] = (time.perf_counter() - t) / 200 * 1e3

    # ---- model + optimizer: exactly as in pretrain.py ----
    model = Transformer(model_cfg).to(device=device, dtype=dt)
    n_params = sum(p.numel() for p in model.parameters())
    if not args.no_compile:
        model = torch.compile(model)
    optimizer = train_utils.build_optimizer(model, cfg)
    model.train()
    step = make_train_step(model, optimizer, sources, cfg)

    tokens_per_step = cfg.batch_size * cfg.accumulation_steps * cfg.context
    report.update(params=n_params, tokens_per_step=tokens_per_step)
    print(f"{args.preset}: {n_params / 1e6:.1f}M params | context {cfg.context}, micro-batch {cfg.batch_size}, "
          f"{cfg.accumulation_steps} micro-batches -> {tokens_per_step:,} tokens/step", flush=True)

    if args.dynamo_logs:
        import logging
        import sys
        torch._logging.set_logs(recompiles=True, graph_breaks=True)
        handler = logging.StreamHandler(sys.stdout)  # stdout, so it lands in the saved _log.txt
        for name in ("torch._dynamo", "torch._inductor"):
            logging.getLogger(name).addHandler(handler)

    # ---- optional: evaluate before training, in the same order as pretrain.py (eval mode compiles first) ----
    if args.eval_first:
        t = time.perf_counter()
        train_utils.evaluate(model, val_in, val_tgt, cfg.batch_size)
        train_utils.evaluate(model, tr_in, tr_tgt, cfg.batch_size)
        report["eval_first_s"] = time.perf_counter() - t
        print(f"eval before training (eval-mode compile): {report['eval_first_s']:.1f} s", flush=True)

    # ---- warmup: the first step includes torch.compile and Triton autotuning ----
    t = time.perf_counter()
    step()
    sync()
    report["first_step_s"] = time.perf_counter() - t
    print(f"first step (compile + autotune): {report['first_step_s']:.1f} s", flush=True)
    for _ in range(args.warmup_steps - 1):
        step()
    sync()
    if args.dynamo_logs:
        from torch._dynamo.utils import counters
        print("dynamo counters after warmup:", {k: dict(v) for k, v in counters.items() if v}, flush=True)

    # ---- memory: weights, grads, optimizer state (the rest of the peak is activations and temporaries) ----
    if on_cuda:
        params = list(model.parameters())
        state = [v for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v)]
        report["memory_static_gb"] = {"weights": tensor_bytes(params) / GB,
                                      "grads (peak, freed after each step)": tensor_bytes(params) / GB,
                                      "optimizer_state": tensor_bytes(state) / GB}
        torch.cuda.reset_peak_memory_stats()

    # ---- timed steps (no profiler) ----
    times = []
    for i in range(args.timed_steps):
        t = time.perf_counter()
        loss, gnorm = step()  # the .item() calls inside wait for the GPU, so this is real wall time
        times.append(time.perf_counter() - t)
        print(f"step {i + 1}/{args.timed_steps}: {times[-1] * 1e3:.1f} ms | loss {loss:.3f} | grad norm {gnorm:.2f}",
              flush=True)
    med = statistics.median(times)
    fpt = flops_per_token(model_cfg, n_params, cfg.context)
    report["speed"] = {"step_ms_median": med * 1e3, "step_ms_mean": statistics.mean(times) * 1e3,
                       "step_ms_min": min(times) * 1e3, "step_ms_max": max(times) * 1e3,
                       "micro_batch_ms": med * 1e3 / cfg.accumulation_steps,
                       "tokens_per_s": tokens_per_step / med,
                       "model_tflops_per_s": fpt * tokens_per_step / med / 1e12,
                       "flops_per_token": fpt,
                       "all_step_ms": [x * 1e3 for x in times]}
    report["memory_train"] = mem_stats()

    # ---- torch.profiler: GPU time by kernel type, and a trace ----
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if on_cuda else [])
    with profile(activities=activities) as prof:
        for _ in range(args.profile_steps):
            step()
        sync()
    events = prof.key_averages()
    sort_key = "self_device_time_total" if on_cuda else "self_cpu_time_total"
    with open(f"{out}_profile.txt", "w") as f:
        f.write(f"Totals over {args.profile_steps} optimizer step(s) "
                f"= {args.profile_steps * cfg.accumulation_steps} micro-batches\n\n")
        f.write(events.table(sort_by=sort_key, row_limit=args.rows))
        f.write("\n\nSame, grouped by the record_function labels in the training step (CPU side):\n")
        labels = [e for e in events if e.key in ANNOTATIONS and e.cpu_time_total > 0]
        for e in labels:
            f.write(f"  {e.key:<20} CPU total {e.cpu_time_total / 1e3:9.1f} ms over {e.count} calls\n")
    if on_cuda:
        cats, kernels = {}, {}
        for e in events:
            if is_kernel(e):
                c = kernel_category(e.key)
                cats[c] = cats.get(c, 0) + e.self_device_time_total
                kernels[e.key] = kernels.get(e.key, 0) + e.self_device_time_total
        gpu_us = sum(cats.values())
        gpu_ms_per_step = gpu_us / args.profile_steps / 1e3
        report["gpu_breakdown"] = {
            "gpu_kernel_ms_per_step": gpu_ms_per_step,
            # kernels on one stream don't overlap, so kernel time / wall time = share of the step the GPU is busy
            "gpu_busy_fraction": min(1.0, gpu_ms_per_step / (med * 1e3)),
            "by_category_pct": {c: 100 * us / gpu_us for c, us in sorted(cats.items(), key=lambda kv: -kv[1])},
            "top_kernels_ms_per_step": {k[:90]: us / args.profile_steps / 1e3 for k, us in
                                        sorted(kernels.items(), key=lambda kv: -kv[1])[:15]},
        }
    if not args.no_trace:
        trace = f"{out}_trace.json"
        prof.export_chrome_trace(trace)
        with open(trace, "rb") as src, gzip.open(trace + ".gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.remove(trace)

    # ---- memory snapshot of one step (open at https://pytorch.org/memory_viz) ----
    if on_cuda and not args.no_memory_snapshot:
        torch.cuda.memory._record_memory_history(max_entries=200_000)
        step()
        sync()
        torch.cuda.memory._dump_snapshot(f"{out}_memory_snapshot.pickle")
        torch.cuda.memory._record_memory_history(enabled=None)

    # ---- the extras a full run adds: evaluation and checkpoints ----
    extras = {}
    if not args.no_eval:
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        for name, (x, y) in {"val": (val_in, val_tgt), "train": (tr_in, tr_tgt)}.items():
            t = time.perf_counter()
            train_utils.evaluate(model, x, y, cfg.batch_size)  # first call may recompile for eval mode
            extras[f"{name}_eval_first_s"] = time.perf_counter() - t
            t = time.perf_counter()
            train_utils.evaluate(model, x, y, cfg.batch_size)
            extras[f"{name}_eval_s"] = time.perf_counter() - t
        report["memory_eval"] = mem_stats()
    if not args.no_ckpt:
        path = Path("/tmp") / f"profile_ckpt_{os.getpid()}.pt"
        t = time.perf_counter()
        train_utils.save_checkpoint(path, model, optimizer, train_cfg=cfg, step=0, tokens_seen=0)
        extras["checkpoint_save_s"] = time.perf_counter() - t
        extras["checkpoint_gb"] = path.stat().st_size / GB
        path.unlink()
    report["extras"] = extras

    # ---- estimate of a full `pretrain.py new` run with this config ----
    n_evals = cfg.steps // cfg.eval_interval + 1 + (cfg.steps % cfg.eval_interval != 0)
    n_ckpts = cfg.steps // cfg.ckpt_interval + 1 + (cfg.schedule == "wsd")  # + final.pt, + pre_decay.pt
    eval_s = extras.get("val_eval_s", 0) + extras.get("train_eval_s", 0)
    est = {"train_h": cfg.steps * med / 3600,
           "eval_h": n_evals * eval_s / 3600,
           "checkpoints_h": n_ckpts * extras.get("checkpoint_save_s", 0) / 3600,
           "startup_h": report["first_step_s"] / 3600}
    est["total_h"] = sum(est.values())
    report["full_run_estimate"] = est

    with open(f"{out}_summary.json", "w") as f:
        json.dump(report, f, indent=2)
    summary = format_summary(report, cfg)
    with open(f"{out}_summary.txt", "w") as f:
        f.write(summary)
    print("\n" + summary, flush=True)
    return report


def format_summary(r, cfg):
    s = r["speed"]
    lines = [f"Profile: {r['preset']} on {r.get('gpu', r['device'])}"
             + (f" (memory capped at {r['memory_limit_gb']:g} GB)" if r.get("memory_limit_gb") else ""),
             f"torch {r['torch']}, compiled={r['compiled']}, bf16 autocast={r['bf16_autocast']}",
             f"dataset {cfg.dataset} ({r['train_shards']} train shards, {r['train_tokens'] / 1e9:.2f}B tokens)",
             f"context {cfg.context}, micro-batch {cfg.batch_size} x {cfg.accumulation_steps} accumulation "
             f"= {r['tokens_per_step']:,} tokens per optimizer step",
             "", "SPEED",
             f"  optimizer step      {s['step_ms_median']:.1f} ms median  (min {s['step_ms_min']:.1f}, "
             f"max {s['step_ms_max']:.1f})",
             f"  micro-batch         {s['micro_batch_ms']:.1f} ms",
             f"  throughput          {s['tokens_per_s']:,.0f} tokens/s",
             f"  model FLOP/s        {s['model_tflops_per_s']:.1f} TFLOP/s  ({s['flops_per_token'] / 1e9:.2f} GFLOP/token)",
             f"  first step          {r['first_step_s']:.1f} s (compile + autotune)",
             f"  CPU batch build     {r['cpu_batch_build_ms']:.2f} ms per micro-batch (memmap read + stack, no GPU)"]
    g = r.get("gpu_breakdown")
    if g:
        lines += [f"  GPU kernel time     {g['gpu_kernel_ms_per_step']:.1f} ms per step "
                  f"-> GPU busy {g['gpu_busy_fraction']:.0%} of the step", "", "GPU TIME BY KERNEL TYPE"]
        lines += [f"  {pct:5.1f}%  {c}" for c, pct in g["by_category_pct"].items()]
        lines += ["", "TOP KERNELS (ms per optimizer step)"]
        lines += [f"  {ms:8.2f}  {k}" for k, ms in g["top_kernels_ms_per_step"].items()]
    m = r.get("memory_train")
    if m:
        st = r["memory_static_gb"]
        rest = m["peak_allocated_gb"] - sum(st.values())
        lines += ["", "MEMORY (training)",
                  f"  peak allocated      {m['peak_allocated_gb']:.2f} GB   (reserved by the allocator: "
                  f"{m['peak_reserved_gb']:.2f} GB, card: {r['gpu_memory_gb']:.0f} GB)",
                  f"    weights (fp32)    {st['weights']:.2f} GB",
                  f"    grads (fp32)      {st['grads (peak, freed after each step)']:.2f} GB",
                  f"    optimizer state   {st['optimizer_state']:.2f} GB",
                  f"    activations etc.  {rest:.2f} GB  (the rest of the peak)"]
    me = r.get("memory_eval")
    if me:
        lines += [f"  eval peak allocated {me['peak_allocated_gb']:.2f} GB"]
    e = r.get("extras", {})
    if e:
        lines += ["", "EXTRAS IN A FULL RUN"]
        if "val_eval_s" in e:
            lines += [f"  evaluate() val      {e['val_eval_s']:.2f} s ({cfg.val_eval_seqs} seqs; first call "
                      f"{e['val_eval_first_s']:.1f} s)",
                      f"  evaluate() train    {e['train_eval_s']:.2f} s ({cfg.train_eval_seqs} seqs)"]
        if "checkpoint_save_s" in e:
            lines += [f"  checkpoint save     {e['checkpoint_save_s']:.1f} s ({e['checkpoint_gb']:.2f} GB, to local disk)"]
    est = r["full_run_estimate"]
    lines += ["", f"ESTIMATED FULL RUN ({cfg.steps:,} steps, eval every {cfg.eval_interval}, "
                  f"checkpoint every {cfg.ckpt_interval})",
              f"  training {est['train_h']:.2f} h + eval {est['eval_h']:.2f} h + checkpoints "
              f"{est['checkpoints_h']:.2f} h + startup {est['startup_h']:.2f} h = {est['total_h']:.2f} h", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
