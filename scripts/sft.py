"""Supervised fine-tuning (SFT): teach a pretrained model the chat template and to answer as the assistant.

  python sft.py runs/big_d1344 --run-name sft_v1                       # from runs/big_d1344/final.pt
  python sft.py runs/big_d1344/final.pt --run-name sft_mix --data smol_smoltalk:0.85,forum:0.15 --epochs 2
  python sft.py runs/big_d1344 --run-name sft_lr3e-4 --max-lr 3e-4     # any SFTConfig field (llm/config.py)
  python sft.py resume runs/sft_v1                                     # continue an interrupted run from its last checkpoint

`resume` takes everything (model, config, optimizer, position in the data) from runs/<name>/ckpt/latest.pt and
continues in the same folder, on exactly the batches the run would have seen. Log rows after the checkpoint are redone.

Each batch row is one conversation, right-padded to the context length (llm/sft_data.py). The loss covers
only the assistant's replies and their <|im_end|>, averaged over every learned token in the optimizer step.
The model and tokenizer come from the starting checkpoint; the optimizer starts fresh (Muon + AdamW, as in
pretraining), with a short warmup and a cosine decay to 0.

Never-trained chat tokens: <|im_start|>, <|im_end|>, <|user|>, <|assistant|> and <|think|> were in the
vocabulary during pretraining but (almost) never in the text, so their embedding rows got no gradient and
their output columns only learned to push their logits down. Starting from a pretrained export, both are
reset to the mean of the other tokens' rows plus init-sized noise (so the tokens stay distinct). The script
prints their norms first, so you can see whether they were trained.

Build the data first: scripts/data_prep/build_sft_dataset.py --dataset smol_smoltalk

Writes runs/<name>/: config.json, train_steps.csv, eval.csv, ckpt/latest.pt (resumable, overwritten every
ckpt_interval steps), final.pt (export, used by sample.py, which then formats prompts with the chat template and
stops at <|im_end|>), loss.png, DONE.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llm import train_utils
from llm.config import SFTConfig, device, dt, use_bf16
from llm.paths import LLM_PATH, RUNS_PATH
from llm.sft_data import ChatTemplate, MixtureSampler, SFTSplit, SPECIAL, EOT
from llm.train_utils import CSVLogger


def parse_args():
    if sys.argv[1:2] == ["resume"]:
        parser = argparse.ArgumentParser(prog="sft.py resume", description="continue an interrupted run in its own folder")
        parser.add_argument("run_dir", type=Path, help="e.g. runs/sft_v1")
        parser.add_argument("--no-compile", action="store_true", help="skip torch.compile (quick tests, Mac)")
        args = parser.parse_args(sys.argv[2:])
        if not (args.run_dir / "ckpt" / "latest.pt").is_file():
            parser.error(f"no checkpoint to resume at {args.run_dir / 'ckpt' / 'latest.pt'}")
        args.resume = True
        return args
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("init", type=Path, help="checkpoint to start from, or a run folder (uses its final.pt)")
    parser.add_argument("--run-name", required=True, help="name of the new folder in runs/")
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile (quick tests, Mac)")
    for f in fields(SFTConfig):
        parser.add_argument("--" + f.name.replace("_", "-"), dest=f.name, type=f.type, default=None)
    args = parser.parse_args()
    if args.init.is_dir():
        args.init = args.init / "final.pt"
    if not args.init.is_file():
        parser.error(f"checkpoint not found: {args.init}")
    if (RUNS_PATH / args.run_name).exists():
        parser.error(f"runs/{args.run_name} already exists. Pick a different --run-name, or use `resume`.")
    args.resume = False
    return args


@torch.no_grad()
def reset_chat_rows(model, template, seed):
    """Embedding rows and output columns of the chat tokens -> mean of the other tokens' + N(0, 0.02) noise."""
    ids = [template.ids[s] for s in SPECIAL if s != EOT]
    emb, out = model.embed.weights, model.decode.weights  # (vocab, dim), (dim, vocab)
    others = torch.ones(emb.shape[0], dtype=torch.bool, device=emb.device)
    others[ids] = False
    print(f"chat-token embedding norms before the reset: "
          + ", ".join(f"{s} {emb[template.ids[s]].norm():.3f}" for s in SPECIAL if s != EOT)
          + f" (median of the other tokens {emb[others].norm(dim=1).median():.3f})", flush=True)
    gen = torch.Generator(device=emb.device).manual_seed(seed)
    noise = lambda *shape: 0.02 * torch.randn(*shape, generator=gen, device=emb.device, dtype=emb.dtype)
    emb[ids] = emb[others].mean(0) + noise(len(ids), emb.shape[1])
    out[:, ids] = out[:, others].mean(1, keepdim=True) + noise(out.shape[0], len(ids))


def main():
    args = parse_args()
    # ---- config, and the starting model with its tokenizer ----
    if args.resume:
        run_dir = args.run_dir
        ckpt = train_utils.load_checkpoint(run_dir / "ckpt" / "latest.pt", device)
        cfg = SFTConfig(**ckpt["train_cfg"])  # no overrides: a resume continues the same run
    else:
        run_dir = RUNS_PATH / args.run_name
        ckpt = train_utils.load_checkpoint(args.init, device)
        cfg = replace(SFTConfig(), **{k: v for k, v in vars(args).items() if k in {f.name for f in fields(SFTConfig)}
                                      and v is not None})
    torch.manual_seed(cfg.seed)
    init_extra = ckpt.get("extra", {})
    tok_rel = init_extra["tokenizer"]  # e.g. data/tokenizers/gpt2.json
    template = ChatTemplate(Tokenizer.from_file(str(LLM_PATH / tok_rel)).compile())
    model = train_utils.load_model(ckpt, device)
    if not args.resume:
        del ckpt
    if not init_extra.get("sft"):
        reset_chat_rows(model, template, cfg.seed)
    model = model.to(dtype=dt)
    assert cfg.context <= model.max_context, f"context {cfg.context} > the model's {model.max_context}"

    # ---- data ----
    tokenizer = Path(tok_rel).stem
    names, weights = list(cfg.mixture), list(cfg.mixture.values())
    train = [SFTSplit(n, tokenizer, "train", cfg.context) for n in names]
    val = {n: SFTSplit(n, tokenizer, "validation", cfg.context).eval_set(cfg.val_rows, device) for n in names}
    sampler = MixtureSampler(train, weights, cfg.seed)
    rows_per_step = cfg.batch_size * cfg.accumulation_steps
    total_rows = cfg.epochs * len(train[0]) / weights[0]  # --epochs counts passes over the first dataset
    steps = math.ceil(total_rows / rows_per_step)
    epochs = {s.name: w * steps * rows_per_step / len(s) for s, w in zip(train, weights)}
    for s in train:
        print(f"{s.name}: {len(s):,} training conversations ({s.too_long:,} longer than {cfg.context} dropped), "
              f"{epochs[s.name]:.2f} epochs", flush=True)
        if epochs[s.name] > 4:
            print(f"WARNING: {s.name} would be seen {epochs[s.name]:.1f} times; the model will start memorizing it. "
                  f"Lower its weight.", flush=True)

    if not args.no_compile:
        model = torch.compile(model)
    optimizer = train_utils.build_optimizer(model, cfg)

    step, tokens_seen, best_val = 0, 0, float("inf")
    if args.resume:
        step, tokens_seen = train_utils.restore_training_state(ckpt, optimizer)
        sampler.load_state_dict(init_extra["sampler"])
        best_val = init_extra["val_loss"]
        del ckpt

    # ---- run folder ----
    if args.resume:
        config = json.loads((run_dir / "config.json").read_text())
        config.setdefault("resumed", []).append({"at_step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    else:
        run_dir.mkdir(parents=True)
        init = args.init.resolve()
        config = {"run_name": run_dir.name, "mode": "sft",
                  "init_from": str(init.relative_to(LLM_PATH) if init.is_relative_to(LLM_PATH) else init),
                  "model_cfg": asdict(getattr(model, "_orig_mod", model).cfg), "sft_cfg": asdict(cfg),
                  "steps": steps, "epochs_at_end": epochs, "train_conversations": {s.name: len(s) for s in train},
                  "val_conversations": {n: v[0].shape[0] for n, v in val.items()},
                  "device": str(device), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config, indent=2), flush=True)

    multi = len(names) > 1
    resume_step = step if args.resume else None  # the logs continue after the checkpoint's step
    train_log = CSVLogger(run_dir / "train_steps.csv",
                          ["step", "train_loss", "learned_tokens", "grad_norm", "lr", "step_time_s"],
                          resume_step=resume_step)
    eval_log = CSVLogger(run_dir / "eval.csv", ["step", "val_loss", "wall_time_s"]
                         + ([f"val_loss_{n}" for n in names] if multi else []), resume_step=resume_step, flush_every=1)
    t_start = time.time()
    extra = {"init_from": config["init_from"], "tokenizer": tok_rel, "context": cfg.context, "sft": True, "data": cfg.data}

    def run_eval():
        nonlocal best_val
        losses = {n: train_utils.evaluate(model, x, y, cfg.batch_size) for n, (x, y) in val.items()}
        val_loss = sum(w * losses[n] for n, w in zip(names, weights))
        eval_log.log(step=step, val_loss=val_loss, wall_time_s=time.time() - t_start,
                     **({f"val_loss_{n}": v for n, v in losses.items()} if multi else {}))
        best_val = min(best_val, val_loss)
        per_ds = " | " + ", ".join(f"{n} {v:.4f}" for n, v in losses.items()) if multi else ""
        print(f"[eval] step {step} | val {val_loss:.4f}{per_ds}", flush=True)

    # ---- training loop ----
    model.train()
    if not args.resume:
        run_eval()  # first point of the curve (a resumed run already has it)
    try:
        while step < steps:
            t0 = time.time()
            # Fetch the whole step's micro-batches first, so each one's loss can be weighted by its share of
            # the step's learned tokens: the step's loss is then the mean over all of them, however unevenly
            # they're spread over the micro-batches.
            batches = [sampler.batch(cfg.batch_size, device) for _ in range(cfg.accumulation_steps)]
            counts = [(y != -100).sum() for _, y in batches]
            total = sum(counts)
            loss_val = 0.0
            for (x, y), n in zip(batches, counts):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    loss = model(x, y) * (n / total)
                loss.backward()
                loss_val += loss.detach()

            lr = train_utils.cosine_decay(step, steps, cfg.max_lr, cfg.warmup_frac)
            optimizer.set_lr(lr)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            optimizer.step()
            model.zero_grad(set_to_none=True)
            step += 1
            tokens_seen += sum(x.numel() for x, _ in batches)  # padding included, as pretraining counts them
            train_log.log(step=step, train_loss=loss_val.item(), learned_tokens=total.item(), grad_norm=grad_norm,
                          lr=lr, step_time_s=time.time() - t0)
            if step % cfg.eval_interval == 0 or step == steps:
                train_log.flush()
                run_eval()
                if step % cfg.ckpt_interval == 0 and step < steps:  # at the end, final.pt is written instead
                    train_utils.save_checkpoint(run_dir / "ckpt" / "latest.pt", model, optimizer, train_cfg=cfg,
                                                step=step, tokens_seen=tokens_seen,
                                                extra={**extra, "val_loss": best_val, "sampler": sampler.state_dict()})
    finally:
        train_log.close()
        eval_log.close()

    # ---- finish ----
    train_utils.save_checkpoint(run_dir / "final.pt", model, extra={**extra, "step": step, "val_loss": best_val})
    train_utils.plot_run(run_dir)
    with open(run_dir / "DONE", "w") as f:
        f.write(f"finished {time.strftime('%Y-%m-%d %H:%M:%S')} after {time.time() - t_start:.0f}s, "
                f"best val {best_val:.4f}\n")
    print(f"done. best val loss {best_val:.4f}. run folder: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
