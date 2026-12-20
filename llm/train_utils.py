import torch
import math
from pathlib import Path
from dataclasses import asdict, fields, is_dataclass
import csv
import os

def _config_to_dict(cfg):
    """Dataclass -> plain dict, keeping only fields that __init__ accepts.
    Derived fields like ModelConfig.head_size (field(init=False)) are left out,
    otherwise ModelConfig(**saved) would fail with an unexpected keyword."""
    if cfg is None:
        return None
    if is_dataclass(cfg):
        return {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init}
    return dict(cfg)


@torch.compile(dynamic=False, fullgraph=True)
def newton_schulz(G, steps: int = 5, eps: float = 1e-7):
    """Approximately orthogonalize each matrix in a stack G (n, rows, cols): Muon's quintic Newton-Schulz
    iteration in bf16, the same math and coefficients as torch.optim.Muon. Compiled and batched, so all
    same-shape matrices go through in one call (a handful of kernels instead of ~40 per matrix)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)  # spectral norm <= 1
    for _ in range(steps):
        A = X @ X.mT
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)  # b*A + c*A@A, rounded once (as torch's addmm)
        X = torch.baddbmm(X, B, X, beta=a)           # a*X + B@X
    if tall:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """Muon with the same update as torch.optim.Muon(nesterov=True, adjust_lr_fn="match_rms_adamw"), made fast:
    parameters are grouped by shape, momentum and weight decay use foreach kernels, and each shape's
    Newton-Schulz is one compiled batched call. torch.optim.Muon loops over the matrices in Python and was
    launch-bound (~2,000 kernels, ~30 ms per step for GQA; experiments.md Dec 14).
    State uses torch's key ("momentum_buffer"), so checkpoints saved with torch.optim.Muon still load."""
    def __init__(self, params, lr=0.0, weight_decay=0.1, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, wd, momentum = group["lr"], group["weight_decay"], group["momentum"]
            by_shape = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
            for shape, params in by_shape.items():
                grads = [p.grad for p in params]
                for p in params:
                    if "momentum_buffer" not in self.state[p]:
                        self.state[p]["momentum_buffer"] = torch.zeros_like(p)
                bufs = [self.state[p]["momentum_buffer"] for p in params]
                torch._foreach_lerp_(bufs, grads, 1 - momentum)
                update = torch.stack(grads).lerp_(torch.stack(bufs), momentum)  # Nesterov
                update = newton_schulz(update, group["ns_steps"]).to(params[0].dtype)
                torch._foreach_mul_(params, 1 - lr * wd)
                # match_rms_adamw: scale so the update's RMS is about an AdamW update's (0.2), for any shape
                torch._foreach_add_(params, update.unbind(0), alpha=-lr * 0.2 * math.sqrt(max(shape)))


class MuonAdamW:
    """Muon for the 2D hidden weight matrices, AdamW for everything else, behind one optimizer's interface
    (set_lr, step, zero_grad, state_dict), so the training loop and checkpoints treat it as one optimizer.
    set_lr(lr) gives Muon lr and AdamW adamw_lr_ratio * lr."""
    def __init__(self, muon, adamw, adamw_lr_ratio=1.0):
        self.muon, self.adamw, self.adamw_lr_ratio = muon, adamw, adamw_lr_ratio

    def set_lr(self, lr):
        for g in self.muon.param_groups:
            g["lr"] = lr
        for g in self.adamw.param_groups:
            g["lr"] = lr * self.adamw_lr_ratio

    @property
    def state(self):
        return {**self.muon.state, **self.adamw.state}

    def step(self):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none)
        self.adamw.zero_grad(set_to_none)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict):
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])


def build_optimizer(model, cfg):
    """Muon on the hidden weight matrices (attention w_qkv and w_o, the FFN weights); AdamW on the embedding,
    the output projection (decode), the norm gains and the biases. Weight decay only on matrices.
    Muon's update is scaled to about the RMS of an AdamW update (match_rms_adamw), so both
    optimizers follow cfg.max_lr and its schedule; AdamW's lr is cfg.adamw_lr_ratio times Muon's."""
    muon_params, decay_params, no_decay_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "embed" not in name and "decode" not in name:
            muon_params.append(p)
        elif p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    muon = Muon(muon_params, lr=0, weight_decay=cfg.muon_weight_decay, momentum=0.95, ns_steps=5)
    adamw = torch.optim.AdamW([{"params": decay_params, "weight_decay": cfg.weight_decay},
                               {"params": no_decay_params, "weight_decay": 0.0}], lr=0)
    return MuonAdamW(muon, adamw, cfg.adamw_lr_ratio)


def save_checkpoint(path, model, optimizer=None, *, train_cfg=None, step=0, tokens_seen=0, extra=None):
    """Save a checkpoint to `path`.

    Training checkpoint (resumable): pass the optimizer, train_cfg, step and tokens_seen.
    Export (weights only, e.g. final.pt for sampling or SFT): pass only the model.

    Always stores the model config, so load_model() can rebuild the model without
    knowing which settings it was trained with. `extra` is a dict for anything
    else you want to keep (tokenizer name, init_from, best val loss, ...).

    Written to a temp file and then renamed, so a crash during the save leaves
    the previous checkpoint intact.
    """
    raw_model = getattr(model, "_orig_mod", model)  # unwrap torch.compile if present
    ckpt = {
        "format_version": 1,
        "model_cfg": _config_to_dict(raw_model.cfg),
        "model": raw_model.state_dict(),
        "extra": dict(extra or {}),
    }
    if optimizer is not None:
        ckpt.update({
            "optimizer": optimizer.state_dict(),
            "train_cfg": _config_to_dict(train_cfg),
            "step": step,
            "tokens_seen": tokens_seen,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        })

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint dict saved by save_checkpoint. Tensors go to `device`.
    weights_only=True: only tensors and plain Python data are unpickled, never code."""
    return torch.load(path, map_location=device, weights_only=True)


def load_model(ckpt, device="cpu"):
    """Rebuild the model from a checkpoint's own config and load its weights.
    Not compiled: call torch.compile on the result yourself if you want it."""
    from .config import ModelConfig
    from .model import Transformer
    model = Transformer(ModelConfig(**ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device)


def restore_training_state(ckpt, optimizer):
    """For `resume`: load the optimizer state and RNG states.
    Returns (step, tokens_seen). Call after the optimizer is created over the
    model's parameters (the model's weights must already be loaded)."""
    if "optimizer" not in ckpt:
        raise ValueError("this checkpoint has no optimizer state (it's an export), so it can't be resumed")
    optimizer.load_state_dict(ckpt["optimizer"])
    rng = ckpt["rng"]
    torch.set_rng_state(rng["torch"].cpu())  # RNG states must be CPU tensors
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    return ckpt["step"], ckpt["tokens_seen"]

@torch.no_grad()  # no autograd graph: eval never calls backward
def evaluate(model, inputs, targets, batch_size):
    """Mean per-token cross-entropy over ALL given sequences.
    Sums token losses and divides by the token count once, so a smaller last batch is weighted correctly.
    Targets of -100 (SFT's unlearned tokens and padding) are skipped and not counted."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for j in range(0, inputs.size(0), batch_size):
        tgt = targets[j:j+batch_size]
        # The model returns the mean loss over this batch's counted tokens (computed in the compiled graph);
        # mean * count = sum, so a smaller last batch is still weighted correctly.
        # Kept on the GPU until the end: one .item() instead of one per batch.
        n = (tgt != -100).sum()
        total_loss += model(inputs[j:j+batch_size], tgt) * n
        total_tokens += n
    if was_training:
        model.train()
    return (total_loss / total_tokens).item()

def WSD(step, max_steps, max_lr, warmup_frac=.05, decay_frac=.1):
    """Warmup-stable-decay: linear warmup, constant, then linear decay to 0
    over the last `decay_frac` of the steps."""
    warmup = int(warmup_frac*max_steps)
    if step < warmup:
        return max_lr/warmup * step
    elif step >= (1-decay_frac)*max_steps:
        return max_lr * (max_steps - step -1)/(decay_frac*max_steps)
    else:
        return max_lr

def cosine_decay(step, max_steps, max_lr, warmup_frac=.05):
    warmup = int(warmup_frac*max_steps)
    if step < warmup:
        return max_lr/warmup * step
    else:
        t = (step-warmup)/(max_steps-warmup-1)
        return 1/2*max_lr*(1+math.cos(math.pi*t))

def decay_start_step(max_steps, decay_frac):
    """First step at which WSD() starts decaying. The pre-decay checkpoint is
    saved after this many optimizer steps."""
    return math.ceil((1-decay_frac)*max_steps)

def plot_run(run_dir):
    """Quick-look loss plot from a run's train_steps.csv and eval.csv -> loss.png."""
    import matplotlib
    matplotlib.use("Agg")  # write to a file; never open a window
    import matplotlib.pyplot as plt
    run_dir = Path(run_dir)
    steps, tr = [], []
    with open(run_dir / "train_steps.csv") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"])); tr.append(float(row["train_loss"]))
    ev_steps, ev = [], []
    with open(run_dir / "eval.csv") as f:
        for row in csv.DictReader(f):
            ev_steps.append(int(row["step"])); ev.append(float(row["val_loss"]))
    plt.figure(figsize=(9, 5))
    plt.plot(steps, tr, alpha=0.3, label="train (per step)")
    plt.plot(ev_steps, ev, marker="o", markersize=3, label="validation")
    plt.xlabel("step"); plt.ylabel("cross-entropy (nats/token)"); plt.yscale("log"); plt.legend(); plt.grid(alpha=0.3)
    plt.savefig(str(run_dir / "loss.png"), dpi=150, bbox_inches="tight")
    plt.close()

class CSVLogger:
    """Append-only CSV log with one row per step.

    New run:     CSVLogger(path, columns)
                 Creates the file and writes the header. Refuses to overwrite
                 an existing file.
    Resumed run: CSVLogger(path, columns, resume_step=N)
                 Drops rows with step > N (logged after the checkpoint the run
                 is resuming from), then appends after the remaining rows.

    Rows are written with keyword arguments, e.g.
        log.log(step=10, train_loss=3.2, lr=1e-3)
    Every column must be given exactly once, so a typo or a missing value
    raises an error instead of silently shifting columns.
    """

    def __init__(self, path, columns, resume_step=None, step_col="step", flush_every=50):
        self.path = Path(path)
        self.columns = list(columns)
        self.step_col = step_col
        self.flush_every = flush_every
        self._rows_since_flush = 0

        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"duplicate column names in {self.columns}")
        if step_col not in self.columns:
            raise ValueError(f"step column {step_col!r} must be one of the columns {self.columns}")

        if resume_step is None:
            if self.path.exists():
                raise FileExistsError(
                    f"{self.path} already exists; pass resume_step to continue it, "
                    f"or use a new run name"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w", newline="")
            self._writer = csv.writer(self._file)
            self._writer.writerow(self.columns)
            self._file.flush()
        else:
            if not self.path.exists():
                raise FileNotFoundError(f"can't resume {self.path}: the file doesn't exist")
            self._trim(resume_step)
            self._file = open(self.path, "a", newline="")
            self._writer = csv.writer(self._file)

    def _trim(self, resume_step):
        """Keep the header and rows with step <= resume_step. Written to a temp
        file first and then renamed, so a crash here can't corrupt the log."""
        with open(self.path, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header != self.columns:
                raise ValueError(
                    f"columns in {self.path} ({header}) don't match the logger's columns ({self.columns})"
                )
            step_idx = header.index(self.step_col)
            kept = [row for row in reader if row and float(row[step_idx]) <= resume_step]

        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(kept)
        os.replace(tmp, self.path)

    def log(self, **values):
        missing = [c for c in self.columns if c not in values]
        unknown = [k for k in values if k not in self.columns]
        if missing or unknown:
            raise ValueError(f"{self.path.name}: missing columns {missing}, unknown columns {unknown}")
        self._writer.writerow([values[c] for c in self.columns])
        self._rows_since_flush += 1
        if self._rows_since_flush >= self.flush_every:
            self.flush()

    def flush(self):
        self._file.flush()
        self._rows_since_flush = 0

    def close(self):
        if not self._file.closed:
            self._file.close()

    # Lets you write `with CSVLogger(...) as log:` so the file is closed even
    # if training crashes.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()