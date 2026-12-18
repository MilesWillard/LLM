"""Hyperparameter and scaling-law sweeps on Modal: many pretrain.py runs in parallel, then one CSV of results.

The sweep calls the deployed training function, so deploy it once, and again after any change to llm/ or
scripts/ (a deployed app keeps the code it was deployed with):

  venv/bin/modal deploy cloud/modal_train.py

Then, from the LLM folder:

  venv/bin/modal run cloud/modal_sweep.py --phase lr --dry-run                 # list the runs and their cost
  venv/bin/modal run --detach cloud/modal_sweep.py --phase lr                  # launch them
  venv/bin/modal run --detach cloud/modal_sweep.py --phase lr_ratio --lr 2e-3
  venv/bin/modal run --detach cloud/modal_sweep.py --phase batch --lr 2e-3
  venv/bin/modal run --detach cloud/modal_sweep.py --phase scaling --lr "384:4e-3,576:3e-3,768:2e-3,960:2e-3,1152:1.5e-3" --seqs 200
  venv/bin/modal run cloud/modal_sweep.py --collect lr                         # -> sweeps/lr.csv, sweeps/lr_evals.csv

Phases (all on FineWeb-Edu 90% + PG-19 10%, the big run's mix, with the gqa_d* size family in config.py):
  lr        shared max_lr in LRS at two widths (gqa_d576, gqa_d768), ~1B tokens each
  lr_ratio  AdamW lr = {1/3, 3} x Muon lr at gqa_d576, and a 20%-vs-10% WSD decay at equal tokens
  batch     tokens per step from 51k to 819k at gqa_d576, ~1B tokens each, at --lr and 2x --lr
  scaling   isoFLOP grid: each size is one WSD "trunk" run, and every smaller compute budget it takes part in
            is a branch that starts its 20% decay from the trunk's checkpoint at the right step. Every run
            warms up for SCALING_WARMUP_STEPS steps, whatever its length

Relaunching a phase skips runs that finished (runs/NAME/DONE on the llm-runs volume) and resumes ones that
stopped part way, so a crashed or cancelled sweep is continued by running the same command again.
"""
import csv
import io
import json
import math
import statistics
import time
from pathlib import Path

import modal

LLM = Path(__file__).resolve().parent.parent
SWEEPS = LLM / "sweeps"
MIX = "fineweb_edu:0.9,pg19:0.1"
VOCAB, CONTEXT = 50_262, 1024
LRS = (5e-4, 1e-3, 2e-3, 4e-3, 8e-3)
BUDGETS = {  # compute budget (FLOPs) -> sizes trained at it: the ones within ~5-80 tokens per non-embedding param
    3e17: (384, 576, 768),
    1e18: (576, 768, 960),
    3e18: (768, 960, 1152),
}
SCALING_WARMUP_STEPS = 500  # the same warmup as the lr phase (5% of its 10k steps)
DECAY = 0.2  # WSD decay fraction of every sweep run (lr_ratio also tests 0.1)
H100_PER_HOUR, EFFECTIVE_FLOPS = 3.95, 2.5e14  # for --dry-run's estimate only (Muon GQA ran at ~2.8e14 on an H100)

runs_volume = modal.Volume.from_name("llm-runs")
app = modal.App("llm-sweep", image=modal.Image.debian_slim(python_version="3.12"))  # the orchestrator only needs modal


# ---------------------------------------------------------------- the size family and its cost

def family(dim):
    """Shape of the gqa_d<dim> preset (llm.config.gqa_family), without importing torch."""
    layers = dim // 64
    hidden = 8 * dim // 3
    attn = dim * dim + 2 * dim * (dim // 3) + dim * dim  # Q, K and V (a third of the heads), output
    return dict(dim=dim, layers=layers, nonembed=layers * (attn + 3 * dim * hidden))


def flops_per_token(dim):
    """Training FLOPs per token: 6 x (non-embedding matmul params + output projection), plus causal attention
    (QK^T and AV over on average half the context, forward + backward = 6 * layers * context * dim)."""
    f = family(dim)
    return 6 * (f["nonembed"] + dim * VOCAB) + 6 * f["layers"] * CONTEXT * dim


def decay_steps_ok(steps, decay_start):
    """True if a WSD run of `steps` steps with decay fraction DECAY starts decaying exactly at decay_start,
    by the same rule as train_utils.decay_start_step / WSD."""
    return math.ceil((1 - DECAY) * steps) == decay_start


def wsd_steps(tokens, tokens_per_step):
    """(total steps, decay start) for a run of about `tokens` tokens, with the decay start a whole step."""
    steps = max(10, round(tokens / tokens_per_step / 5) * 5)  # a multiple of 5, so 0.8 * steps is whole
    while not decay_steps_ok(steps, round((1 - DECAY) * steps)):
        steps += 5
    return steps, round((1 - DECAY) * steps)


# ---------------------------------------------------------------- the phases

def job(name, args, after=None, **meta):
    return dict(name=name, args=args, after=after, meta=meta)


def new_args(name, dim, steps, lr, seqs=100, **extra):
    """pretrain.py arguments for a fresh sweep run. seqs = sequences per step (micro-batches of up to 20)."""
    micro = min(seqs, 20) if seqs > 100 else 10
    eval_interval = max(50, steps // 20 // 50 * 50)
    args = ["new", "--run-name", name, "--preset", f"gqa_d{dim}", "--tokenizer", "gpt2", "--dataset", MIX,
            "--steps", str(steps), "--max-lr", str(lr), "--decay-frac", str(DECAY),
            "--batch-size", str(micro), "--accumulation-steps", str(seqs // micro),
            "--eval-interval", str(eval_interval), "--ckpt-interval", str(4 * eval_interval),
            "--val-eval-seqs", "400"]
    for k, v in extra.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    return args


def phase_jobs(phase, lr=None, seqs=100):
    jobs = []
    if phase == "lr":
        for dim in (576, 768):
            for x in LRS:
                name = f"sw_lr_d{dim}_lr{x:g}"
                jobs.append(job(name, new_args(name, dim, 10_000, x, keep_ckpts=8000),
                                dim=dim, lr=x, seqs=100, steps=10_000))
    elif phase == "lr_ratio":
        assert lr, "--lr (the best lr at d576 from the lr phase) is required"
        for ratio in (1 / 3, 3):
            name = f"sw_ratio_d576_lr{lr:g}_r{ratio:.2g}"
            jobs.append(job(name, new_args(name, 576, 10_000, lr, adamw_lr_ratio=ratio),
                            dim=576, lr=lr, seqs=100, steps=10_000, adamw_lr_ratio=ratio))
        # 10% vs 20% decay at equal tokens: the lr-phase run decays over its last 20% (8000 -> 10000), so
        # a branch from its step-8000 checkpoint that runs stable to 9000 and decays 9000 -> 10000 is the 10% version
        parent = f"sw_lr_d576_lr{lr:g}"
        name = f"sw_decay10_d576_lr{lr:g}"
        jobs.append(job(name, ["branch", f"runs/{parent}/ckpt/step_8000.pt", "--run-name", name,
                               "--steps", "10000", "--decay-frac", "0.1"],
                        dim=576, lr=lr, seqs=100, steps=10_000, decay_frac=0.1))
    elif phase == "batch":
        assert lr, "--lr (the best lr at d576 from the lr phase) is required"
        for s in (50, 200, 400, 800):
            for x in ((lr,) if s == 50 else (lr, 2 * lr)):
                steps = 10_000 * 100 // s
                name = f"sw_batch_d576_seqs{s}_lr{x:g}"
                jobs.append(job(name, new_args(name, 576, steps, x, seqs=s), dim=576, lr=x, seqs=s, steps=steps))
    elif phase == "scaling":
        assert lr, '--lr per size is required, e.g. --lr "384:4e-3,576:3e-3,768:2e-3,960:2e-3,1152:1.5e-3"'
        lrs = {int(k): float(v) for k, v in (p.split(":") for p in lr.split(","))}
        tokens_per_step = seqs * CONTEXT
        for dim in sorted({d for sizes in BUDGETS.values() for d in sizes}):
            budgets = sorted(c for c, sizes in BUDGETS.items() if dim in sizes)
            plans = [(c, *wsd_steps(c / flops_per_token(dim), tokens_per_step)) for c in budgets]
            (c_top, trunk_steps, _), branches = plans[-1], plans[:-1]
            trunk = f"sw_scale_d{dim}_C{c_top:.0e}"
            keep = ",".join(str(start) for _, _, start in branches)
            # the same warmup for every size and budget (the branches inherit the trunk's)
            warmup = SCALING_WARMUP_STEPS / trunk_steps
            jobs.append(job(trunk, new_args(trunk, dim, trunk_steps, lrs[dim], seqs=seqs, warmup_frac=f"{warmup:.6f}",
                                            **({"keep_ckpts": keep} if keep else {})),
                            dim=dim, lr=lrs[dim], seqs=seqs, steps=trunk_steps, budget=c_top))
            for c, steps, start in branches:
                name = f"sw_scale_d{dim}_C{c:.0e}"
                jobs.append(job(name, ["branch", f"runs/{trunk}/ckpt/step_{start}.pt", "--run-name", name,
                                       "--steps", str(steps)],
                                after=trunk, dim=dim, lr=lrs[dim], seqs=seqs, steps=steps, budget=c))
    else:
        raise SystemExit(f"unknown phase {phase!r}: lr, lr_ratio, batch or scaling")
    for j in jobs:
        m = j["meta"]
        m["tokens"] = m["steps"] * m["seqs"] * CONTEXT
        m["flops"] = m["tokens"] * flops_per_token(m["dim"])
    return jobs


def new_flops(jobs):
    """FLOPs actually spent: a branch only pays for the steps after its branch point."""
    total = 0.0
    for j in jobs:
        m = j["meta"]
        if j["args"][0] == "branch":
            start = int(j["args"][1].rsplit("step_", 1)[1].split(".")[0])
            total += m["flops"] * (1 - start / m["steps"])
        else:
            total += m["flops"]
    return total


# ---------------------------------------------------------------- running them (in the cloud, so the Mac can sleep)

@app.function(timeout=24 * 3600, volumes={"/runs": runs_volume})
def run_jobs(phase: str, jobs: list):
    """Launch every job on the deployed llm-train app, each once its parent (if any) has finished.
    Skips runs that are already DONE; resumes runs that have a checkpoint but no DONE."""
    train = modal.Function.from_name("llm-train", "train")
    runs = Path("/runs")
    (runs / "_sweeps").mkdir(exist_ok=True)
    (runs / "_sweeps" / f"{phase}.json").write_text(json.dumps(jobs, indent=2))
    runs_volume.commit()

    status, calls, pending = {}, {}, list(jobs)
    while pending or calls:
        runs_volume.reload()
        for j in list(pending):
            if j["after"] and j["after"] not in status:
                continue
            pending.remove(j)
            name, run = j["name"], runs / j["name"]
            if j["after"] and status[j["after"]] != 0:
                status[name] = "parent failed"
                print(f"skip {name}: {j['after']} failed", flush=True)
            elif (run / "DONE").exists():
                status[name] = 0
                print(f"skip {name}: already done", flush=True)
            else:
                args = ["resume", f"runs/{name}"] if (run / "ckpt" / "latest.pt").exists() else j["args"]
                calls[name] = train.spawn(args)
                print(f"launched {name}: {' '.join(args)}", flush=True)
        for name, call in list(calls.items()):
            try:
                code, _ = call.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:  # the container itself failed (e.g. preempted): report and move on
                code = f"error: {e!r}"
            status[name] = code
            del calls[name]
            print(f"finished {name}: {code}", flush=True)
        time.sleep(30)
    print(json.dumps(status, indent=2), flush=True)
    return status


# ---------------------------------------------------------------- collecting results

def read_text(path):
    return b"".join(runs_volume.read_file(path)).decode()


def collect_phase(phase):
    """sweeps/<phase>.csv: one row per run with its settings, size, compute and final losses.
    sweeps/<phase>_evals.csv: every eval of every run (the loss curves). The run folders stay on the
    llm-runs volume (modal_train.py --fetch NAME downloads one)."""
    jobs = json.loads(read_text(f"/_sweeps/{phase}.json"))
    rows, curves = [], []
    for j in jobs:
        name, m = j["name"], j["meta"]
        row = dict(run=name, parent=j["after"] or "", dim=m["dim"], layers=family(m["dim"])["layers"],
                   nonembed_params=family(m["dim"])["nonembed"], lr=m["lr"],
                   adamw_lr_ratio=m.get("adamw_lr_ratio", 1.0), decay_frac=m.get("decay_frac", DECAY),
                   seqs_per_step=m["seqs"], steps=m["steps"], tokens=m["tokens"], flops=m["flops"],
                   budget=m.get("budget", ""))
        try:
            evals = list(csv.DictReader(io.StringIO(read_text(f"/{name}/eval.csv"))))
            config = json.loads(read_text(f"/{name}/config.json"))
            step_times = [float(r["step_time_s"]) for r in csv.DictReader(io.StringIO(read_text(f"/{name}/train_steps.csv")))]
        except Exception:
            rows.append({**row, "status": "missing"})
            continue
        last = evals[-1]
        done = int(last["step"]) == m["steps"]
        row.update(params=config["params"], status="done" if done else f"at step {last['step']}",
                   val_loss=float(last["val_loss"]), train_eval_loss=float(last["train_eval_loss"]),
                   min_val_loss=min(float(r["val_loss"]) for r in evals),
                   median_step_s=statistics.median(step_times) if step_times else "")
        for k, v in last.items():
            if k.startswith("val_loss_"):
                row[k] = float(v)
        rows.append(row)
        curves += [{"run": name, **r} for r in evals]
    SWEEPS.mkdir(exist_ok=True)
    out = SWEEPS / f"{phase}.csv"
    for path, table in ((out, rows), (SWEEPS / f"{phase}_evals.csv", curves)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in table for k in r)))
            w.writeheader()
            w.writerows(table)
    print(f"wrote {out} ({len(rows)} runs) and its loss curves")
    for r in rows:
        print(f"  {r['run']:<40} {r['status']:<14} val {r.get('val_loss', float('nan')):.4f}")


@app.local_entrypoint()
def main(phase: str = "", lr: str = "", seqs: int = 100, dry_run: bool = False, collect: str = ""):
    if collect:
        collect_phase(collect)
        return
    if not phase:
        raise SystemExit("pass --phase (lr, lr_ratio, batch, scaling) or --collect PHASE")
    jobs = phase_jobs(phase, lr=(lr if phase == "scaling" else float(lr)) if lr else None, seqs=seqs)
    flops = new_flops(jobs)
    hours = flops / EFFECTIVE_FLOPS / 3600
    for j in jobs:
        m = j["meta"]
        print(f"{j['name']:<40} d{m['dim']:<5} lr {m['lr']:<7g} {m['tokens'] / 1e9:5.2f}B tokens "
              f"{m['flops']:.1e} FLOPs  {'after ' + j['after'] if j['after'] else ''}")
    print(f"{len(jobs)} runs, {flops:.2e} FLOPs to spend: about {hours:.1f} H100-hours, ${hours * H100_PER_HOUR:.0f} "
          f"(at {EFFECTIVE_FLOPS:.1e} FLOP/s; small models run below that, so treat it as a floor)")
    if dry_run:
        return
    print(f"launching; follow it at modal.com/apps (app llm-sweep). With --detach, closing this terminal "
          f"doesn't stop it. When it's done: venv/bin/modal run cloud/modal_sweep.py --collect {phase}", flush=True)
    print(run_jobs.remote(phase, jobs))
