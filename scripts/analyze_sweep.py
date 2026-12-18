"""Plots and fits for the sweep results in sweeps/ (written by cloud/modal_sweep.py --collect PHASE).

  venv/bin/python scripts/analyze_sweep.py lr        # val loss vs lr per width, best lr per width   -> sweeps/lr.png
  venv/bin/python scripts/analyze_sweep.py batch     # val loss vs batch size at each lr             -> sweeps/batch.png
  venv/bin/python scripts/analyze_sweep.py scaling   # isoFLOP fits, compute-optimal size and tokens -> sweeps/scaling.png
  venv/bin/python scripts/analyze_sweep.py scaling --dollars 100,200,300

Scaling (Chinchilla's approach 2): at each compute budget C, fit val loss as a parabola in log(non-embedding
params); its minimum is N_opt(C). Then fit N_opt = a * C^b across budgets and read off N and D = C / (FLOPs
per token) for the big run's budget. The FLOPs and the measured s/step convert dollars into C.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SWEEPS = Path(__file__).resolve().parent.parent / "sweeps"
VOCAB, CONTEXT = 50_262, 1024
H100_PER_HOUR = 3.95


def load(phase):
    with open(SWEEPS / f"{phase}.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "done"]
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def family(dim):
    """Same as modal_sweep.family: shape of the gqa_d<dim> preset."""
    dim = int(dim)
    layers, hidden = dim // 64, 8 * dim // 3
    attn = 2 * dim * dim + 2 * dim * (dim // 3)
    return dict(dim=dim, layers=layers, nonembed=layers * (attn + 3 * dim * hidden))


def flops_per_token(dim):
    f = family(dim)
    return 6 * (f["nonembed"] + dim * VOCAB) + 6 * f["layers"] * CONTEXT * dim


def parabola_min(x, y):
    """Minimum of a quadratic fit y(x); x is usually log2(lr) or log(N)."""
    a, b, c = np.polyfit(x, y, 2)
    return (-b / (2 * a), c - b * b / (4 * a)) if a > 0 else (x[np.argmin(y)], min(y))


def analyze_lr(_):
    rows = load("lr")
    fig, ax = plt.subplots(figsize=(6, 4))
    best = {}
    for dim in sorted({r["dim"] for r in rows}):
        rs = sorted((r for r in rows if r["dim"] == dim), key=lambda r: r["lr"])
        x, y = np.log2([r["lr"] for r in rs]), np.array([r["val_loss"] for r in rs])
        i = int(np.argmin(y))
        # the parabola uses the best point and its neighbours only, so a diverged high-lr run can't skew it
        lo, hi = max(0, i - 1), min(len(rs), i + 2)
        xm, ym = parabola_min(x[lo:hi], y[lo:hi]) if hi - lo == 3 else (x[i], y[i])
        best[dim] = 2 ** xm
        ax.plot([r["lr"] for r in rs], y, "o-", label=f"d{int(dim)} (fit min {2 ** xm:.2g}: {ym:.3f})")
        for r in rs:
            print(f"d{int(dim)}  lr {r['lr']:<7g} val {r['val_loss']:.4f}  "
                  + "  ".join(f"{k[9:]} {r[k]:.4f}" for k in r if k.startswith("val_loss_")))
    ax.set(xscale="log", xlabel="max_lr (Muon; AdamW = ratio x this)", ylabel="final val loss",
           title="LR sweep, ~1B tokens, FineWeb-Edu 90% + PG-19 10%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SWEEPS / "lr.png", dpi=120)
    dims = sorted(best)
    if len(dims) >= 2:
        k = math.log(best[dims[-1]] / best[dims[0]]) / math.log(dims[-1] / dims[0])
        print(f"best lr ~ dim^{k:.2f} between d{int(dims[0])} and d{int(dims[-1])}")
        for d in (384, 576, 768, 960, 1152, 1344, 1536):
            print(f"  extrapolated best lr at d{d}: {best[dims[0]] * (d / dims[0]) ** k:.2g}")
    print(f"wrote {SWEEPS / 'lr.png'}")


def analyze_batch(_):
    rows = load("batch")
    fig, ax = plt.subplots(figsize=(6, 4))
    for lr in sorted({r["lr"] for r in rows}):
        rs = sorted((r for r in rows if r["lr"] == lr), key=lambda r: r["seqs_per_step"])
        ax.plot([r["seqs_per_step"] * CONTEXT for r in rs], [r["val_loss"] for r in rs], "o-", label=f"lr {lr:g}")
        for r in rs:
            print(f"lr {lr:<7g} {int(r['seqs_per_step']) * CONTEXT:>8,} tokens/step  {int(r['steps']):>6} steps  "
                  f"val {r['val_loss']:.4f}  {r['median_step_s']:.3f} s/step")
    ax.set(xscale="log", xlabel="tokens per step", ylabel="final val loss", title="Batch size at ~1B tokens (d576)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SWEEPS / "batch.png", dpi=120)
    print(f"wrote {SWEEPS / 'batch.png'}")


def analyze_scaling(args):
    rows = load("scaling")
    budgets = sorted({r["budget"] for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    opt = []
    for c in budgets:
        rs = sorted((r for r in rows if r["budget"] == c), key=lambda r: r["nonembed_params"])
        x, y = np.log([r["nonembed_params"] for r in rs]), np.array([r["val_loss"] for r in rs])
        line = ax1.plot(np.exp(x), y, "o", label=f"C = {c:.0e}")[0]
        if len(rs) >= 3:
            xm, ym = parabola_min(x, y)
            xs = np.linspace(x.min() - 0.3, x.max() + 0.3, 50)
            ax1.plot(np.exp(xs), np.polyval(np.polyfit(x, y, 2), xs), "-", color=line.get_color(), alpha=0.5)
            opt.append((c, math.exp(xm), ym))
            print(f"C {c:.0e}: optimum ~{math.exp(xm) / 1e6:.0f}M non-embedding params, val {ym:.4f}"
                  + ("  (edge of the grid: extrapolated)" if not x.min() <= xm <= x.max() else ""))
    ax1.set(xscale="log", xlabel="non-embedding params", ylabel="final val loss", title="isoFLOP curves")
    ax1.legend()
    if len(opt) < 2:
        raise SystemExit("need at least two budgets with 3+ sizes each")
    cs, ns, _ = map(np.array, zip(*opt))
    b, log_a = np.polyfit(np.log(cs), np.log(ns), 1)
    print(f"N_opt = {math.exp(log_a):.3g} * C^{b:.3f}   (Chinchilla: ~C^0.5)")
    ax2.plot(cs, ns, "o")
    # dollars -> FLOPs, from the measured throughput of the largest scaling runs
    big = max(rows, key=lambda r: r["nonembed_params"])
    flops_per_s = flops_per_token(big["dim"]) * big["seqs_per_step"] * CONTEXT / big["median_step_s"]
    print(f"throughput at d{int(big['dim'])}: {flops_per_s:.2e} FLOP/s "
          f"({flops_per_s / 989e12:.0%} of an H100's dense bf16 peak)")
    c_line = np.logspace(math.log10(cs.min()), math.log10(1e20), 50)
    ax2.plot(c_line, math.exp(log_a) * c_line ** b, "-", alpha=0.6)
    for dollars in (float(d) for d in args.dollars.split(",")):
        c = dollars / H100_PER_HOUR * 3600 * flops_per_s
        n = math.exp(log_a) * c ** b
        dim = min(range(192, 4097, 192), key=lambda d: abs(math.log(family(d)["nonembed"] / n)))
        d_tokens = c / flops_per_token(dim)
        hours = dollars / H100_PER_HOUR
        print(f"${dollars:.0f} ({hours:.0f} H100-h, C {c:.1e}): N_opt {n / 1e6:.0f}M non-embedding -> gqa_d{dim} "
              f"({family(dim)['nonembed'] / 1e6:.0f}M + {2 * VOCAB * dim / 1e6:.0f}M embedding), "
              f"{d_tokens / 1e9:.1f}B tokens ({d_tokens / family(dim)['nonembed']:.0f} per non-embedding param)")
        ax2.plot([c], [n], "*", markersize=12, label=f"${dollars:.0f}")
    ax2.set(xscale="log", yscale="log", xlabel="compute (FLOPs)", ylabel="optimal non-embedding params",
            title=f"N_opt ~ C^{b:.2f}")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(SWEEPS / "scaling.png", dpi=120)
    print(f"wrote {SWEEPS / 'scaling.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["lr", "batch", "scaling"])
    p.add_argument("--dollars", default="100,200,300", help="scaling: big-run budgets to size the model for")
    args = p.parse_args()
    {"lr": analyze_lr, "batch": analyze_batch, "scaling": analyze_scaling}[args.phase](args)
