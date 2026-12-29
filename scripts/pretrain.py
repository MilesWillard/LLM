"""Pretraining.

  python pretrain.py new    --run-name NAME [--preset gpt2_small] [--dataset pg19] [TrainConfig overrides]
  python pretrain.py new    --run-name NAME --dataset fineweb_edu:0.8,pg19:0.2    # a mixture (relative weights)
  python pretrain.py resume runs/NAME
  python pretrain.py branch runs/NAME/ckpt/pre_decay.pt --run-name NEW_NAME [--steps N] [--decay-frac F] [--eval-interval N] [--dataset MIX]
  python pretrain.py extend runs/NAME/final.pt --run-name NEW_NAME --rope-scale 32 --context 32768 [TrainConfig overrides]

`extend` is long-context training with YaRN: the parent's weights, its model config with a new rope_scale
(relative to the context it was pretrained on, model_cfg.rope_context), a fresh optimizer and schedule from
step 0. Every TrainConfig field can be set, as with `new`; the defaults are TrainConfig's, so pass at least
--steps, --max-lr, --context, --batch-size and --accumulation-steps, and fewer --val-eval-seqs/--train-eval-seqs
(each one is a whole window). E.g. 400 steps, lr 1.5e-4, 5% warmup then a linear decay to 0:
  --steps 400 --max-lr 1.5e-4 --warmup-frac 0.05 --decay-frac 0.95 --batch-size 1 --accumulation-steps 16
  --eval-interval 50 --ckpt-interval 100 --val-eval-seqs 40 --train-eval-seqs 10 --dataset pg19:0.7,fineweb_edu:0.3

Every run lives in runs/<name>/:
  config.json                 model + train config, dataset stats, lineage
  train_steps.csv, eval.csv   logs
  ckpt/latest.pt              resumable checkpoint, saved every ckpt_interval steps and at the end
  ckpt/pre_decay.pt           resumable checkpoint taken just before the WSD decay (branch point)
  ckpt/step_<k>.pt            extra branch points, at the steps in --keep-ckpts
  final.pt                    export: weights + model config (for sampling / SFT)
  loss.png, DONE
"""
from llm.model import Transformer
from llm.config import ModelConfig, PRESETS, TrainConfig, device, dt, use_bf16
from llm import train_utils, data
from llm.train_utils import CSVLogger
from llm.paths import LLM_PATH, RUNS_PATH
import torch
from dataclasses import fields, replace, asdict

import logging
from tokenizers import Tokenizer
from pathlib import Path
import argparse
import json
import math
import time

torch._logging.set_logs(inductor=logging.ERROR)


# TrainConfig fields that `branch` may change. Everything else comes from the parent checkpoint.
BRANCH_OVERRIDES = {"steps", "decay_frac", "eval_interval", "ckpt_interval", "dataset"}



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-compile", action="store_true", help="skip torch.compile (quick tests, Mac)")

    run_name = argparse.ArgumentParser(add_help=False)
    run_name.add_argument("--run-name", type=str, required=True, help="name of the new folder in runs/")

    # 'new': every TrainConfig field can be set. Defaults are None so we can tell
    # "not given" from "given the default"; the real defaults live in TrainConfig.
    new = subparsers.add_parser("new", parents=[common, run_name], help="start a fresh run")
    new.add_argument("--preset", choices=sorted(PRESETS), default="gpt2_small", help="model size (see model.PRESETS)")
    extend = subparsers.add_parser("extend", parents=[common, run_name],
                                   help="long-context training with YaRN, from a checkpoint's weights (fresh optimizer)")
    extend.add_argument("checkpoint", type=Path, help="e.g. runs/my-run/final.pt (any checkpoint with weights)")
    extend.add_argument("--rope-scale", dest="rope_scale", type=float, required=True,
                        help="YaRN factor s: the new max context is s * the parent's rope_context")
    for p in (new, extend):
        for f in fields(TrainConfig):
            kwargs = dict(choices=['wsd', 'cosine']) if f.name == 'schedule' else {}
            p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=f.type, default=None, **kwargs)

    resume = subparsers.add_parser("resume", parents=[common], help="continue an interrupted run in its own folder")
    resume.add_argument("run_dir", type=Path, help="e.g. runs/my-run")

    branch = subparsers.add_parser("branch", parents=[common, run_name],
                                   help="start a new run from a checkpoint, keeping its optimizer state and step")
    branch.add_argument("checkpoint", type=Path, help="e.g. runs/my-run/ckpt/pre_decay.pt")
    branch.add_argument("--steps", type=int, default=None)
    branch.add_argument("--decay-frac", dest="decay_frac", type=float, default=None)
    branch.add_argument("--eval-interval", dest="eval_interval", type=int, default=None)
    branch.add_argument("--ckpt-interval", dest="ckpt_interval", type=int, default=None)
    branch.add_argument("--dataset", type=str, default=None,
                        help="change the data mix from here on, e.g. a higher-quality mix for the WSD decay")

    args = parser.parse_args()

    # Fail before anything slow happens.
    if args.mode in ("new", "branch", "extend"):
        if (RUNS_PATH / args.run_name).exists():
            parser.error(f"runs/{args.run_name} already exists. Pick a different --run-name, or use `resume`.")
    if args.mode == "resume" and not (args.run_dir / "ckpt" / "latest.pt").is_file():
        parser.error(f"no checkpoint to resume at {args.run_dir / 'ckpt' / 'latest.pt'}")
    if args.mode in ("branch", "extend") and not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    return args


def project_relative(path):
    """Path as written in config.json: relative to the LLM folder when possible."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(LLM_PATH))
    except ValueError:
        return str(path)


def overrides_from(args, allowed):
    return {k: v for k, v in vars(args).items() if k in allowed and v is not None}


def main():
    args = parse_args()

    # ---- configs: built in exactly one place ----
    ckpt = None          # resume/branch: a training checkpoint, restored with its optimizer, step and RNG
    init_weights = None  # extend: only the weights of the parent
    if args.mode == "new":
        run_dir = RUNS_PATH / args.run_name
        model_cfg = PRESETS[args.preset]
        train_cfg = replace(TrainConfig(), **overrides_from(args, {f.name for f in fields(TrainConfig)}))
        model_cfg.vocab = Tokenizer.from_file(str(data.tokenizer_path(train_cfg.tokenizer))).compile().get_vocab_size()
        init_from = None
    elif args.mode == "resume":
        run_dir = args.run_dir
        ckpt = train_utils.load_checkpoint(run_dir / "ckpt" / "latest.pt", device)
        model_cfg = ModelConfig(**ckpt["model_cfg"])
        train_cfg = TrainConfig(**ckpt["train_cfg"])   # no overrides: a resume continues the same run
        init_from = ckpt["extra"].get("init_from")
    elif args.mode == "branch":
        run_dir = RUNS_PATH / args.run_name
        ckpt = train_utils.load_checkpoint(args.checkpoint, device)
        if "optimizer" not in ckpt:
            raise SystemExit(f"{args.checkpoint} is an export (no optimizer state). Branch from a file in ckpt/ instead.")
        model_cfg = ModelConfig(**ckpt["model_cfg"])
        train_cfg = replace(TrainConfig(**ckpt["train_cfg"]), **overrides_from(args, BRANCH_OVERRIDES))
        init_from = project_relative(args.checkpoint)
        if ckpt["step"] >= train_cfg.steps:
            raise SystemExit(f"the checkpoint is already at step {ckpt['step']}; pass --steps larger than that")
    else:  # extend
        run_dir = RUNS_PATH / args.run_name
        parent = train_utils.load_checkpoint(args.checkpoint, device)
        model_cfg = replace(ModelConfig(**parent["model_cfg"]), rope_scale=args.rope_scale)
        train_cfg = replace(TrainConfig(), **overrides_from(args, {f.name for f in fields(TrainConfig)}))
        init_weights = parent["model"]
        init_from = project_relative(args.checkpoint)
        del parent

    if ckpt is None:
        torch.manual_seed(train_cfg.seed)

    # ---- data: one dataset or a mixture; each dataset gets its own val and train-eval windows ----
    sources = data.load_mixture(train_cfg.mixture, train_cfg.tokenizer)
    eval_sets = {s.name: (data.get_seqs(s.val, train_cfg.val_eval_seqs, train_cfg.context, device),
                          data.get_seqs(s.train, train_cfg.train_eval_seqs, train_cfg.context, device))
                 for s in sources}
    stats = {s.name: data.dataset_stats(s.name, train_cfg.tokenizer) for s in sources}
    multi = len(sources) > 1

    # ---- model and optimizer ----
    model = Transformer(model_cfg)
    assert train_cfg.context <= model.max_context, \
        f"context {train_cfg.context} > the model's max context {model.max_context} (rope_context * rope_scale)"
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    if init_weights is not None:
        model.load_state_dict(init_weights)
        del init_weights
    model = model.to(device=device, dtype=dt)
    if not args.no_compile:
        model = torch.compile(model)

    optimizer = train_utils.build_optimizer(model, train_cfg)

    step, tokens_seen = 0, 0
    if ckpt is not None:
        # restores the optimizer and the RNG streams (so batches continue exactly where they left off)
        step, tokens_seen = train_utils.restore_training_state(ckpt, optimizer)
    start_step = step
    del ckpt

    # ---- run folder, config.json, logs ----
    tokens_per_step = train_cfg.batch_size * train_cfg.accumulation_steps * train_cfg.context
    if args.mode == "resume":
        with open(run_dir / "config.json") as f:
            config = json.load(f)
        config.setdefault("resumed", []).append({"at_step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    else:
        run_dir.mkdir(parents=True)
        config = {
            "run_name": run_dir.name, "mode": args.mode, "init_from": init_from, "start_step": start_step,
            "preset": getattr(args, "preset", None),
            "model_cfg": asdict(model_cfg), "train_cfg": asdict(train_cfg),
            "params": sum(p.numel() for p in model.parameters()),
            "tokens_per_step": tokens_per_step,
            "mixture": train_cfg.mixture,
            # passes over each dataset by the end: its share of the tokens / its size
            "epochs_at_end": {s.name: s.weight * train_cfg.steps * tokens_per_step / s.train_tokens for s in sources},
            "val_tokens": sum(v[0].numel() for v, _ in eval_sets.values()),
            "train_eval_tokens": sum(t[0].numel() for _, t in eval_sets.values()),
            # one dataset: its stats at the top level, as before mixtures
            **({"data_stats": stats} if multi else stats[sources[0].name]),
            "device": str(device), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config, indent=2), flush=True)
    for s in sources:
        epochs = s.weight * train_cfg.steps * tokens_per_step / s.train_tokens
        if epochs > 4:
            print(f"WARNING: {s.name} would be seen {epochs:.1f} times by the end of the run. "
                  f"Repeating data more than ~4 times gives diminishing returns: lower its weight.", flush=True)

    resume_step = step if args.mode == "resume" else None
    train_log = CSVLogger(run_dir / "train_steps.csv",
                          ["step", "tokens_seen", "train_loss", "grad_norm", "lr", "step_time_s"],
                          resume_step=resume_step)
    # with a mixture, val_loss / val_bpb / train_eval_loss are mixture-weighted averages, and each dataset
    # also gets its own columns (the per-dataset numbers are the ones comparable across different mixes)
    per_ds_cols = [f"{c}_{s.name}" for s in sources for c in ("val_loss", "val_bpb", "train_eval_loss")] if multi else []
    eval_log = CSVLogger(run_dir / "eval.csv",
                         ["step", "tokens_seen", "val_loss", "val_ppl", "val_bpb", "train_eval_loss", "wall_time_s"]
                         + per_ds_cols,
                         resume_step=resume_step, flush_every=1)

    extra = {"init_from": init_from, "dataset": train_cfg.dataset, "context": train_cfg.context,
             "tokenizer": str(data.tokenizer_path(train_cfg.tokenizer).relative_to(LLM_PATH))}

    def save(name):
        train_utils.save_checkpoint(run_dir / "ckpt" / name, model, optimizer, train_cfg=train_cfg,
                                    step=step, tokens_seen=tokens_seen, extra=extra)

    t_start = time.time()
    best_val = float("inf")

    def run_eval():
        nonlocal best_val
        row, val_loss, val_bpb, train_eval_loss = {}, 0.0, 0.0, 0.0
        for s in sources:
            (v_in, v_tgt), (t_in, t_tgt) = eval_sets[s.name]
            v = train_utils.evaluate(model, v_in, v_tgt, train_cfg.batch_size)
            t = train_utils.evaluate(model, t_in, t_tgt, train_cfg.batch_size)
            bpt = stats[s.name].get("validation_bytes_per_token")
            b = v / math.log(2) / bpt if bpt else float("nan")
            row.update({f"val_loss_{s.name}": v, f"val_bpb_{s.name}": b, f"train_eval_loss_{s.name}": t})
            val_loss += s.weight * v
            val_bpb += s.weight * b
            train_eval_loss += s.weight * t
        eval_log.log(step=step, tokens_seen=tokens_seen, val_loss=val_loss, val_ppl=math.exp(val_loss),
                     val_bpb=val_bpb, train_eval_loss=train_eval_loss, wall_time_s=time.time() - t_start,
                     **(row if multi else {}))
        best_val = min(best_val, val_loss)
        per_ds = " | " + ", ".join(f"{s.name} {row[f'val_loss_{s.name}']:.4f}" for s in sources) if multi else ""
        print(f"[eval] step {step} | val {val_loss:.4f} (ppl {math.exp(val_loss):.1f}, bpb {val_bpb:.3f}) "
              f"| train(eval) {train_eval_loss:.4f}{per_ds}", flush=True)

    def lr_at(s):
        if train_cfg.schedule == 'wsd':
            return train_utils.WSD(s, train_cfg.steps, train_cfg.max_lr, train_cfg.warmup_frac, train_cfg.decay_frac)
        return train_utils.cosine_decay(s, train_cfg.steps, train_cfg.max_lr, train_cfg.warmup_frac)

    keep_steps = train_cfg.keep_steps
    pre_decay_step = train_utils.decay_start_step(train_cfg.steps, train_cfg.decay_frac) if train_cfg.schedule == 'wsd' else None

    # ---- training loop ----
    model.train()
    if args.mode != "resume":
        run_eval()  # first point of this run's curve (a resumed run already has it)
    micro_batch = 0
    loss_val = 0.0
    t0 = time.time()
    try:
        while step < train_cfg.steps:
            micro_batch += 1
            inpts, tgts = data.mixture_batches(sources, train_cfg.context, train_cfg.batch_size, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                # the model computes the loss itself, inside the compiled graph
                loss = model(inpts, tgts) / train_cfg.accumulation_steps
            loss.backward()
            # summed on the GPU: .item() here would make the CPU wait for the GPU after every micro-batch
            loss_val += loss.detach()
            tokens_seen += tgts.numel()
            if micro_batch % train_cfg.accumulation_steps != 0:
                continue

            lr = lr_at(step)
            optimizer.set_lr(lr)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip).item()
            optimizer.step()
            model.zero_grad(set_to_none=True)
            step += 1
            train_log.log(step=step, tokens_seen=tokens_seen, train_loss=loss_val.item(), grad_norm=grad_norm,
                          lr=lr, step_time_s=time.time() - t0)

            if step % train_cfg.eval_interval == 0 or step == train_cfg.steps:
                train_log.flush()
                run_eval()
                if step % train_cfg.ckpt_interval == 0 or step == train_cfg.steps:
                    save("latest.pt")
            if step == pre_decay_step:
                save("pre_decay.pt")
            if step in keep_steps:
                save(f"step_{step}.pt")
            loss_val = 0.0
            t0 = time.time()
    finally:
        train_log.close()
        eval_log.close()

    # ---- finish ----
    train_utils.save_checkpoint(run_dir / "final.pt", model, extra={**extra, "step": step, "val_loss": best_val})
    train_utils.plot_run(run_dir)
    with open(run_dir / "DONE", "w") as f:
        f.write(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')} after {time.time()-t_start:.0f}s "
                f"(this session), best val {best_val:.4f}\n")
    print(f"done. best val loss this session {best_val:.4f}. run folder: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
