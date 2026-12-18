"""Validation loss at each token position (0..context-1), for several checkpoints, on a Modal GPU.

Answers "where in the window does one model lose to another?": position 0 predicts with no context,
position 1023 with 1023 tokens of context. Every model is scored on the same validation windows, so the
per-position differences are paired.

Run from the LLM folder with your venv:
  venv/bin/modal run cloud/modal_position_loss.py
  venv/bin/modal run cloud/modal_position_loss.py --runs "ReGLU:sinusoidal,RoPE:rope_scaled" --windows 1000

--runs is a comma list of run:variant. The variant says how that checkpoint's model embedded positions,
since model.py only holds the current version:
  sinusoidal   x * sqrt(dim) + sinusoidal PE, no rotation (model.py up to Dec 11 05:36, e.g. ReGLU)
  rope_scaled  x * sqrt(dim), RoPE in attention (the first RoPE run)
  rope         raw embedding, RoPE in attention (current model.py, e.g. no-scale)
Each run's final.pt is uploaded to the llm-runs volume first if it isn't there yet.
The script also re-scores the 200 windows pretrain.py evaluates, as a check that each variant
reproduces its run's final val loss in eval.csv.
Results (JSON) land in scratch/position_loss/<time>/ on your Mac.
"""
import json
import time
from pathlib import Path

import modal

GPU = "H100"
LLM = Path(__file__).resolve().parent.parent
REMOTE_LLM = "/root/LLM"
DATA_VOL = "/vol"
data_volume = modal.Volume.from_name("llm-data")
runs_volume = modal.Volume.from_name("llm-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy")
    .env({"PYTHONPATH": REMOTE_LLM})
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
)
app = modal.App("llm-position-loss", image=image)

VARIANTS = ("sinusoidal", "rope_scaled", "rope")


@app.function(gpu=GPU, timeout=3600, volumes={DATA_VOL: data_volume, f"{REMOTE_LLM}/runs": runs_volume})
def position_loss(runs: list[tuple[str, str]], windows: int, dataset: str, tokenizer: str, batch_size: int):
    import math

    import numpy as np
    import torch
    import torch.nn.functional as F

    from llm import data, model as model_module
    from llm.train_utils import load_checkpoint, load_model

    device = torch.device("cuda")
    val_dir = Path(DATA_VOL) / "datasets" / dataset / "tokens" / tokenizer / "validation"
    shards = [np.memmap(p, dtype=np.uint16, mode="r") for p in sorted(val_dir.glob(f"{dataset}_validation_*.bin"))]

    def per_token_loss(m, variant, x, y):
        """(B, C) cross-entropy per token, with the position handling the checkpoint was trained with."""
        h = m.embed(x)
        C = x.shape[1]
        if variant == "sinusoidal":
            h = model_module.PositionalEncoding()(h)      # x * sqrt(dim) + PE, the training-time code
        elif variant == "rope_scaled":
            h = h * math.sqrt(h.shape[-1])
        qk = torch.bfloat16
        if variant == "sinusoidal":                          # cos=1, sin=0: the rotation is exactly the identity
            cos = torch.ones_like(m.rope_cos[:, :, :C], dtype=qk)
            sin = torch.zeros_like(m.rope_sin[:, :, :C], dtype=qk)
        else:
            cos, sin = m.rope_cos[:, :, :C].to(qk), m.rope_sin[:, :, :C].to(qk)
        for block in m.blocks:
            h = block(h, cos, sin)
        logits = m.decode(m.RMS(h))
        return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none").view(y.shape)

    @torch.no_grad()
    def score(m, variant, x_all, y_all):
        out = []
        for j in range(0, x_all.shape[0], batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(per_token_loss(m, variant, x_all[j:j + batch_size], y_all[j:j + batch_size]).cpu())
        return torch.cat(out)  # (windows, C)

    results = {}
    for run, variant in runs:
        assert variant in VARIANTS, f"unknown variant {variant!r} (one of {VARIANTS})"
        ckpt = load_checkpoint(Path(REMOTE_LLM) / "runs" / run / "final.pt", device="cpu")
        context = ckpt.get("train_cfg", {}).get("context", 1024)
        val_seqs = ckpt.get("train_cfg", {}).get("val_eval_seqs", 200)
        m = load_model(ckpt, device).eval()
        x, y = data.get_seqs(shards, windows, context, device)
        losses = score(m, variant, x, y)                                     # (windows, C)
        xs, ys = data.get_seqs(shards, val_seqs, context, device)            # pretrain.py's eval windows
        check = score(m, variant, xs, ys).mean().item()
        # Per position averaged over windows, plus per window averaged over 32-position buckets
        # (enough for paired standard errors without shipping every token's loss).
        results[run] = {"variant": variant, "context": context, "check_val_loss": check, "check_windows": val_seqs,
                        "per_position": losses.mean(0).tolist(),
                        "per_window_bucket32": losses.view(losses.shape[0], -1, 32).mean(-1).tolist()}
        print(f"{run} ({variant}): mean over {windows} windows {losses.mean():.4f}; "
              f"pretrain.py's {val_seqs} windows {check:.4f}", flush=True)
        del m, ckpt
        torch.cuda.empty_cache()
    return results


def ensure_on_volume(run: str):
    """Upload runs/<run>/final.pt to the llm-runs volume if it isn't there yet."""
    file = LLM / "runs" / run / "final.pt"
    remote = f"/{run}/final.pt"
    try:
        runs_volume.listdir(remote)
        return
    except Exception:
        pass
    if not file.exists():
        raise SystemExit(f"{file} not found locally and not on the llm-runs volume")
    print(f"Uploading {file} to the llm-runs volume ({file.stat().st_size / 1e6:,.0f} MB)...", flush=True)
    with runs_volume.batch_upload() as batch:
        batch.put_file(file, remote)


@app.local_entrypoint()
def main(runs: str = "ReGLU:sinusoidal,RoPE:rope_scaled,no-scale:rope", windows: int = 2000,
         dataset: str = "pg19", tokenizer: str = "gpt2", batch_size: int = 20):
    pairs = [tuple(r.strip().split(":")) for r in runs.split(",")]
    for run, _ in pairs:
        ensure_on_volume(run)
    results = position_loss.remote(pairs, windows, dataset, tokenizer, batch_size)
    out = LLM / "scratch" / "position_loss" / time.strftime("%Y-%m-%d_%H%M")
    out.mkdir(parents=True, exist_ok=True)
    (out / "position_loss.json").write_text(json.dumps({"windows": windows, "dataset": dataset, "runs": results}))
    print(f"Saved {out / 'position_loss.json'}")
