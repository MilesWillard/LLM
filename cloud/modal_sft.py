"""SFT on Modal: build the SFT datasets on the "llm-data" volume, fine-tune with scripts/sft.py on a GPU, and
download the run folder to runs/ on your Mac.

Run from the LLM folder:
  uv run modal run --detach cloud/modal_sft.py --step build --dataset smol_smoltalk
  uv run modal run --detach cloud/modal_sft.py --step build --dataset forum_4chan
  uv run modal run --detach cloud/modal_sft.py --step train --args "runs/big_d1344 --run-name sft_v1"
  uv run modal run cloud/modal_sft.py --step fetch --name sft_v1        # download (again) after it's done

build   runs scripts/data_prep/build_sft_dataset.py on Modal (CPU), writing to /datasets/<dataset>/sft/<tokenizer>/
        on the volume. The tokenizer must already be on the volume (modal_data.py puts it there). Rebuilding
        overwrites. Prints how many conversations it kept and how many fit in 1024 tokens.
train   --args is passed to sft.py exactly as you'd type it locally. The starting checkpoint must be in a run
        folder on the "llm-runs" volume (where modal_train.py leaves every pretraining run), and the SFT data
        of every dataset in --data on "llm-data" (the data is small, so it's copied to the container's disk).
        If Modal restarts the job, the run starts over (sft.py has no resume; a run takes a few hours).
        The run folder also gets modal_log.txt and modal_info.json, as with modal_train.py.
"""
import shlex
import sys
from pathlib import Path

import modal

GPU = "H100"
LLM = Path(__file__).resolve().parent.parent
LOCAL_RUNS = LLM / "runs"
REMOTE_LLM = "/root/LLM"  # same layout as your folder
DATA_VOL = "/vol"
data_volume = modal.Volume.from_name("llm-data")
runs_volume = modal.Volume.from_name("llm-runs")

build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets", "tokenizers==1.0.0", "numpy", "torch")  # llm/sft_data.py imports torch
    .env({"PYTHONPATH": REMOTE_LLM})
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
    .add_local_dir(LLM / "scripts", f"{REMOTE_LLM}/scripts", ignore=lambda p: p.suffix != ".py")
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")  # as modal_train.py
    .pip_install("numpy", "matplotlib", "tokenizers==1.0.0")
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .env({"PYTHONPATH": REMOTE_LLM})
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
    .add_local_dir(LLM / "scripts", f"{REMOTE_LLM}/scripts", ignore=lambda p: p.suffix != ".py")
)
app = modal.App("llm-sft")


@app.function(image=build_image, volumes={DATA_VOL: data_volume}, cpu=8, memory=16384, timeout=3 * 3600)
def build(dataset: str, tokenizer: str):
    import subprocess
    (Path(REMOTE_LLM) / "data").symlink_to(DATA_VOL)  # data/ is the volume, so the build writes straight to it
    code = subprocess.call([sys.executable, "-u", "scripts/data_prep/build_sft_dataset.py",
                            "--dataset", dataset, "--tokenizer", tokenizer], cwd=REMOTE_LLM)
    data_volume.commit()
    return code


def arg_value(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


@app.function(image=train_image, gpu=GPU, timeout=24 * 3600,
              volumes={DATA_VOL: data_volume, f"{REMOTE_LLM}/runs": runs_volume})
def train(args: list[str]):
    import json
    import shutil
    import subprocess
    import threading
    import time

    import torch
    from llm.config import SFTConfig, parse_mixture

    name = arg_value(args, "--run-name")
    run_dir = Path(REMOTE_LLM) / "runs" / name
    call_marker = Path(REMOTE_LLM) / "runs" / "_calls" / f"{modal.current_function_call_id()}.json"
    if call_marker.exists() and run_dir.exists():
        print(f"restarted call: starting runs/{name} again", flush=True)
        shutil.rmtree(run_dir)
    call_marker.parent.mkdir(exist_ok=True)
    call_marker.write_text(json.dumps({"run": name, "args": args}))
    runs_volume.commit()

    # ---- the tokenizer comes from the starting checkpoint's extra; the SFT data of each dataset is copied ----
    init = Path(REMOTE_LLM) / args[0]
    init = init / "final.pt" if init.is_dir() else init
    tok_rel = torch.load(init, map_location="cpu", weights_only=True, mmap=True)["extra"]["tokenizer"]
    tokenizer = Path(tok_rel).stem
    vol, local = Path(DATA_VOL), Path(REMOTE_LLM) / "data"
    shutil.rmtree(local, ignore_errors=True)  # a reused container may hold an earlier call's data
    for dataset in parse_mixture(arg_value(args, "--data", SFTConfig.data)):
        src = vol / "datasets" / dataset / "sft" / tokenizer
        if not src.is_dir():
            raise SystemExit(f"no /datasets/{dataset}/sft/{tokenizer} on the llm-data volume: "
                             f"run --step build --dataset {dataset} first")
        shutil.copytree(src, local / "datasets" / dataset / "sft" / tokenizer)
    (local / "tokenizers").symlink_to(vol / "tokenizers")

    stop = threading.Event()

    def commit_loop():  # save runs/ to the volume every few minutes
        while not stop.wait(300):
            runs_volume.commit()
    threading.Thread(target=commit_loop, daemon=True).start()

    info = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "command": "python scripts/sft.py " + shlex.join(args), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    log_lines = []
    proc = subprocess.Popen([sys.executable, "-u", "scripts/sft.py", *args], cwd=REMOTE_LLM,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_lines.append(line)
    code = proc.wait()
    stop.set()
    if run_dir.is_dir():
        info.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), exit_code=code)
        (run_dir / "modal_info.json").write_text(json.dumps([info], indent=2))
        (run_dir / "modal_log.txt").write_text("".join(log_lines))
    runs_volume.commit()
    print(f"sft.py exited with code {code}", flush=True)
    return code


def download_run(name):
    """runs/<name> on the volume -> runs/<name> on your Mac."""
    entries = [e for e in runs_volume.listdir(f"/{name}", recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    if not entries:
        raise SystemExit(f"no run named {name!r} on the llm-runs volume")
    for e in entries:
        dst = LOCAL_RUNS / e.path.lstrip("/")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        with open(tmp, "wb") as f:
            for chunk in runs_volume.read_file(e.path):
                f.write(chunk)
        tmp.replace(dst)
        print(f"Saved {dst} ({e.size / 1e6:,.1f} MB)")


@app.local_entrypoint()
def main(step: str, dataset: str = "", tokenizer: str = "gpt2", args: str = "", name: str = "", gpu: str = GPU):
    if step == "build":
        code = build.remote(dataset, tokenizer)
        print(f"build_sft_dataset.py exited with code {code}")
    elif step == "train":
        argv = shlex.split(args)
        name = arg_value(argv, "--run-name")
        if name is None:
            raise SystemExit('--args needs --run-name, e.g. --args "runs/big_d1344 --run-name sft_v1"')
        fn = train if gpu == GPU else train.with_options(gpu=gpu)
        call = fn.spawn(argv)
        print(f"Fine-tuning runs/{name} on {gpu} ({call.object_id}). Follow it at modal.com/apps.\n"
              f"If you close this terminal, download it later with:\n"
              f"  uv run modal run cloud/modal_sft.py --step fetch --name {name}", flush=True)
        if call.get() == 0:
            download_run(name)
    elif step == "fetch":
        download_run(name)
    else:
        raise SystemExit(f"unknown --step {step!r}: build, train or fetch")
