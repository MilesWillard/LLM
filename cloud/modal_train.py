"""Run pretrain.py on a Modal GPU and download the run folder to runs/ on your Mac.

Run from the LLM folder with your venv. Always use --detach: then closing the terminal (or the Mac
sleeping) doesn't stop the run. If the terminal stays open, the run folder downloads by itself at the end.

  venv/bin/modal run --detach cloud/modal_train.py --args "new --run-name gpt2_small_v2"
  venv/bin/modal run --detach cloud/modal_train.py --args "new --run-name lr2e-3 --max-lr 2e-3 --steps 5000"
  venv/bin/modal run --detach cloud/modal_train.py --args "new --run-name mix --dataset fineweb_edu:0.8,pg19:0.2"
  venv/bin/modal run --detach cloud/modal_train.py --args "resume runs/gpt2_small_v2"
  venv/bin/modal run --detach cloud/modal_train.py --args "branch runs/gpt2_small_v2/ckpt/pre_decay.pt --run-name long --steps 30000"
  venv/bin/modal run cloud/modal_train.py --fetch gpt2_small_v2              # download (again) after it's done
  venv/bin/modal run cloud/modal_train.py --fetch gpt2_small_v2 --no-ckpt    # logs, plots and final.pt only
  venv/bin/modal run cloud/modal_train.py --list                             # runs stored on Modal

--args is passed to pretrain.py exactly as you'd type it locally (new / resume / branch).
Add --gpu to use another Modal GPU (default RTX-PRO-6000, the same sm_120 architecture as the 5070).

Where things live on Modal:
  Volume "llm-data"  data/: tokenizers/ and datasets/ (built by modal_data.py). The token shards of every
                     dataset in the run's mixture (datasets/<dataset>/tokens/<tokenizer>/) are copied to the
                     container's local disk before training, so random batch reads aren't network reads.
                     The dataset (or mixture) and tokenizer come from --args (`new`, and `branch --dataset`)
                     or from the run's config.json (`resume`, `branch`).
  Volume "llm-runs"  runs/: every run folder, with its checkpoints. It's saved as training goes, so a
                     crashed or timed-out run can be resumed on Modal with `resume runs/NAME`.
Each run folder also gets modal_log.txt (everything pretrain.py printed) and modal_info.json (GPU, torch
version, command, start and end time), since config.json only says "cuda".
"""
import shlex
import sys
from pathlib import Path

import modal

GPU = "H100"
LLM = Path(__file__).resolve().parent.parent
SCRIPTS = LLM / "scripts"
LOCAL_RUNS = LLM / "runs"

REMOTE_LLM = "/root/LLM"  # same layout as your folder, so pretrain.py finds data/ and runs/ by itself
DATA_VOL = "/vol"
data_volume = modal.Volume.from_name("llm-data")
runs_volume = modal.Volume.from_name("llm-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # CUDA 12.8+ build of PyTorch (brings a matching Triton): required for Blackwell / sm_120
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "matplotlib", "tokenizers==1.0.0")  # pretrain.py reads the tokenizer's vocab size
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .env({"PYTHONPATH": REMOTE_LLM})  # so `import llm` works, like `pip install -e .` on your Mac
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
    .add_local_dir(SCRIPTS, f"{REMOTE_LLM}/scripts", ignore=lambda p: p.suffix != ".py")
)
app = modal.App("llm-train", image=image)


def run_name_from(args):
    """The run folder pretrain.py will write to, from its own arguments."""
    if args and args[0] in ("new", "branch") and "--run-name" in args:
        return args[args.index("--run-name") + 1]
    if args and args[0] == "resume" and len(args) > 1:
        return Path(args[1]).name
    raise SystemExit("--args must start with new/branch (with --run-name) or `resume runs/NAME`")


def arg_value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def train_cfg_from(args):
    """The run's TrainConfig, as pretrain.py will build it: TrainConfig's defaults plus the --args for `new`;
    the run's config.json (on the llm-runs volume, mounted at runs/) for `resume`, plus the overrides for `branch`.
    Only used to pick the data to copy (which datasets, which tokenizer, how many tokens)."""
    import json
    from dataclasses import fields, replace
    from llm.config import TrainConfig
    if args[0] == "new":
        cfg = TrainConfig()
    else:
        path = Path(REMOTE_LLM) / args[1]
        run_dir = path if args[0] == "resume" else path.parent.parent  # runs/NAME/ckpt/x.pt -> runs/NAME
        cfg = TrainConfig(**json.loads((run_dir / "config.json").read_text())["train_cfg"])
    if args[0] == "resume":
        return cfg
    overrides = {}
    for f in fields(TrainConfig):
        value = arg_value(args, "--" + f.name.replace("_", "-"))
        if value is not None:
            overrides[f.name] = f.type(value)
    return replace(cfg, **overrides)


COPY_MARGIN = 1.5  # copy 1.5x the train tokens a dataset will contribute, so windows rarely repeat


def train_shards_to_copy(shards, tokens_needed):
    """The train shards to copy: spread evenly over the whole dataset (golden-ratio order over the sorted
    shard list), stopping once they hold COPY_MARGIN * tokens_needed. The order is fixed, so a longer run
    copies a superset of a shorter one's shards, and a resume or branch sees the same shards as its parent."""
    import math
    order = sorted(range(len(shards)), key=lambda i: (i * (math.sqrt(5) - 1) / 2) % 1)
    picked, tokens = [], 0
    for i in order:
        if tokens >= COPY_MARGIN * tokens_needed:
            break
        picked.append(shards[i])
        tokens += shards[i].stat().st_size // 2  # uint16 tokens
    return sorted(picked)


@app.function(gpu=GPU, timeout=24 * 3600, volumes={DATA_VOL: data_volume, f"{REMOTE_LLM}/runs": runs_volume})
def train(args: list[str]):
    import json
    import shutil
    import subprocess
    import threading
    import time

    import torch

    # ---- a call that Modal restarted (its machine went away) continues the run it started ----
    name = run_name_from(args)
    call_marker = Path(REMOTE_LLM) / "runs" / "_calls" / f"{modal.current_function_call_id()}.json"
    run_dir = Path(REMOTE_LLM) / "runs" / name
    if call_marker.exists() and args[0] in ("new", "branch"):
        if (run_dir / "ckpt" / "latest.pt").exists():
            print(f"restarted call: resuming runs/{name} from its last checkpoint", flush=True)
            args = ["resume", f"runs/{name}"]
        elif run_dir.exists():
            print(f"restarted call: runs/{name} has no checkpoint yet, starting it again", flush=True)
            shutil.rmtree(run_dir)
    call_marker.parent.mkdir(exist_ok=True)
    call_marker.write_text(json.dumps({"run": name, "args": args}))
    runs_volume.commit()

    # ---- data: Volume -> local disk, for every dataset of the mixture. Validation and done/ are copied whole;
    # train only as many shards as the run will read (FineWeb-Edu 100BT is ~200 GB). The text stays on the
    # Volume (dataset_stats reads the done/ records, or the text's file sizes for older builds) ----
    cfg = train_cfg_from(args)
    run_tokens = cfg.steps * cfg.batch_size * cfg.accumulation_steps * cfg.context
    vol, local = Path(DATA_VOL), Path(REMOTE_LLM) / "data"
    shutil.rmtree(local, ignore_errors=True)  # Modal may reuse a container that already holds an earlier call's data
    for dataset, weight in cfg.mixture.items():
        src = vol / "datasets" / dataset / "tokens" / cfg.tokenizer
        dst = local / "datasets" / dataset / "tokens" / cfg.tokenizer
        if not src.is_dir():
            raise SystemExit(f"no /datasets/{dataset}/tokens/{cfg.tokenizer} on the llm-data volume (see modal_data.py)")
        t = time.time()
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("train", "test"))
        all_train = sorted((src / "train").glob("*.bin"))
        train = train_shards_to_copy(all_train, weight * run_tokens)
        (dst / "train").mkdir()
        for f in train:
            shutil.copy(f, dst / "train" / f.name)
        if (vol / "datasets" / dataset / "text").exists():
            (local / "datasets" / dataset / "text").symlink_to(vol / "datasets" / dataset / "text")
        gb = sum(f.stat().st_size for f in dst.rglob("*.bin")) / 1e9
        print(f"copied {dataset}/{cfg.tokenizer} tokens ({gb:.1f} GB, {len(train)} of {len(all_train)} train shards) "
              f"from the volume in {time.time() - t:.0f} s", flush=True)
    (local / "tokenizers").symlink_to(vol / "tokenizers")

    # ---- save runs/ to the Volume every few minutes while training (checkpoints are written atomically) ----
    stop = threading.Event()

    def commit_loop():
        while not stop.wait(300):
            runs_volume.commit()
    threading.Thread(target=commit_loop, daemon=True).start()

    info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "command": "python scripts/pretrain.py " + shlex.join(args), "dataset_volume": "llm-data",
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    log_lines = []
    proc = subprocess.Popen([sys.executable, "-u", "scripts/pretrain.py", *args], cwd=REMOTE_LLM,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_lines.append(line)
    code = proc.wait()
    stop.set()

    # ---- extras in the run folder (appended to, so a resumed run keeps its history) ----
    run_dir = Path(REMOTE_LLM) / "runs" / name
    if run_dir.is_dir():
        info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), exit_code=code)
        info_path = run_dir / "modal_info.json"
        sessions = json.loads(info_path.read_text()) if info_path.exists() else []
        info_path.write_text(json.dumps(sessions + [info], indent=2))
        with open(run_dir / "modal_log.txt", "a") as f:
            f.write(f"===== {info['started']}  {info['command']}  ({info['gpu']})\n")
            f.writelines(log_lines)
    runs_volume.commit()
    print(f"pretrain.py exited with code {code}", flush=True)
    return code, name


def download_run(name, ckpt=True):
    """runs/<name> on the Volume -> runs/<name> on your Mac. Overwrites files with the same name."""
    entries = [e for e in runs_volume.listdir(f"/{name}", recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    if not entries:
        raise SystemExit(f"no run named {name!r} on the volume (see --list)")
    for e in entries:
        rel = e.path.lstrip("/")
        if not ckpt and rel.startswith(f"{name}/ckpt/"):
            continue
        dst = LOCAL_RUNS / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        with open(tmp, "wb") as f:
            for chunk in runs_volume.read_file(e.path):
                f.write(chunk)
        tmp.replace(dst)  # a cut-off download never leaves a half-written checkpoint behind
        print(f"Saved {dst} ({e.size / 1e6:,.1f} MB)")


@app.local_entrypoint()
def main(args: str = "", gpu: str = GPU, fetch: str = "", no_ckpt: bool = False,
         list: bool = False):
    if list:
        for e in runs_volume.listdir("/"):
            print(e.path)
        return
    if fetch:
        download_run(fetch, ckpt=not no_ckpt)
        return
    argv = shlex.split(args)
    name = run_name_from(argv)
    fn = train if gpu == GPU else train.with_options(gpu=gpu)
    call = fn.spawn(argv)
    print(f"Training runs/{name} on {gpu} ({call.object_id}). Follow it at modal.com/apps.\n"
          f"If you close this terminal, download it later with:\n"
          f"  venv/bin/modal run cloud/modal_train.py --fetch {name}", flush=True)
    code, name = call.get()
    if code == 0:
        download_run(name, ckpt=not no_ckpt)
    else:
        print(f"pretrain.py failed (exit code {code}). Whatever it saved is on the volume: "
              f"--fetch {name}, or `resume runs/{name}`.")
