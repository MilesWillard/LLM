"""Profile real pretraining steps (profile_pretrain.py) on a Modal GPU.

Run from the LLM folder with your venv:
  venv/bin/modal run cloud/modal_profile.py
  venv/bin/modal run cloud/modal_profile.py --vram-limit-gb 12            # behave like the RTX 5070
  venv/bin/modal run cloud/modal_profile.py --args "--context 2048 --batch-size 2 --accumulation-steps 50"
  venv/bin/modal run cloud/modal_profile.py --name nocompile --args "--no-compile"
  venv/bin/modal run --detach cloud/modal_profile.py --background    # long runs: start, close the terminal,
  venv/bin/modal run cloud/modal_profile.py --fetch <folder>          # ...and download the results later

Anything in --args goes straight to profile_pretrain.py (every TrainConfig field can be overridden).
Results land in profiles/<tag>/ on your Mac, where <tag> has the GPU and settings so runs don't overwrite.

The data lives on the Modal Volume "llm-data" (same layout as data/; built by modal_data.py). The token
shards for --dataset (one dataset or a mixture, e.g. --dataset fineweb_edu:0.8,pg19:0.2) and --tokenizer are copied to the container's local disk before profiling, so reading
batches behaves like your local SSD rather than a network volume.
"""
import contextlib
import io
import shlex
import sys
import time
import traceback
from pathlib import Path

import modal

# RTX PRO 6000: the only Blackwell GPU on Modal with the same architecture as the RTX 5070 (sm_120),
# so the kernels compile and autotune the same way. It's much bigger and faster than a 5070:
# compare relative results, and use --vram-limit-gb 12 to see what fits on your card.
GPU = "RTX-PRO-6000"

LLM = Path(__file__).resolve().parent.parent
SCRIPTS = LLM / "scripts"
PROFILES = LLM / "profiles"  # results are saved here on your Mac

REMOTE_LLM = "/root/LLM"  # same layout as your folder, so data.py finds data/ by itself
VOLUME_PATH = "/vol"
volume = modal.Volume.from_name("llm-data")

image = (
    modal.Image.debian_slim(python_version="3.12")
    # CUDA 12.8+ build of PyTorch (brings a matching Triton): required for Blackwell / sm_120
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "matplotlib", "tokenizers==1.0.0")  # profile_pretrain imports pretrain.py, which imports tokenizers
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .env({"PYTHONPATH": REMOTE_LLM})  # so `import llm` works, like `pip install -e .` on your Mac
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
    .add_local_dir(SCRIPTS, f"{REMOTE_LLM}/scripts", ignore=lambda p: p.suffix != ".py")
)
app = modal.App("llm-profile", image=image)


class Tee(io.TextIOBase):
    """Write printed output to the Modal log and to a buffer we save as a log file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


@app.function(gpu=GPU, timeout=3600, volumes={VOLUME_PATH: volume})
def profile_remote(tag: str, folder: str, dataset: str, tokenizer: str, extra_args: list[str]):
    import os
    import shutil
    import time

    out_dir = Path("/tmp/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(Tee(sys.stdout, log)):
        try:
            # Volume -> local disk, so random batch reads aren't network reads (token shards only, not the text)
            from llm.config import parse_mixture
            vol, local = Path(VOLUME_PATH), Path(REMOTE_LLM) / "data"
            for ds in parse_mixture(dataset):
                src = vol / "datasets" / ds / "tokens" / tokenizer
                dst = local / "datasets" / ds / "tokens" / tokenizer
                if not src.is_dir():
                    raise SystemExit(f"no /datasets/{ds}/tokens/{tokenizer} on the llm-data volume")
                t = time.time()
                shutil.copytree(src, dst)
                gb = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e9
                print(f"copied {ds}/{tokenizer} from the volume: {gb:.1f} GB in {time.time() - t:.0f} s", flush=True)
            (local / "tokenizers").symlink_to(vol / "tokenizers")

            os.chdir(f"{REMOTE_LLM}/scripts")
            sys.path.insert(0, f"{REMOTE_LLM}/scripts")
            import profile_pretrain
            profile_pretrain.main(["--out", str(out_dir / tag), "--dataset", dataset, "--tokenizer", tokenizer,
                                   *extra_args])
        except Exception:
            traceback.print_exc(file=sys.stdout)  # so it lands in the saved log too
            ok = False
    (out_dir / f"{tag}_log.txt").write_text(log.getvalue())
    # also kept on the volume, so a run started with --background can be fetched later
    shutil.copytree(out_dir, Path(VOLUME_PATH) / "profiles" / folder, dirs_exist_ok=True)
    volume.commit()
    return ok, {p.name: p.read_bytes() for p in out_dir.iterdir() if p.is_file()}


@app.local_entrypoint()
def main(args: str = "", vram_limit_gb: float = 0, dataset: str = "pg19", tokenizer: str = "gpt2", name: str = "",
         background: bool = False, fetch: str = ""):
    if fetch:  # download a finished --background run: --fetch <folder name>
        save(fetch, {Path(e.path).name: b"".join(volume.read_file(e.path))
                     for e in volume.listdir(f"/profiles/{fetch}")})
        return
    extra = shlex.split(args)
    if vram_limit_gb:
        extra += ["--memory-limit-gb", str(vram_limit_gb)]
    # GPU and settings in the name, so different runs never overwrite each other; the folder adds the time
    tag = f"{GPU}_{dataset.replace(':', '-').replace(',', '+')}_{tokenizer}" + (f"_{name}" if name else "") + settings_tag(extra)
    folder = f"{time.strftime('%Y-%m-%d_%H%M')}_{tag}"

    if background:  # use with `modal run --detach`: the run continues after this command exits
        profile_remote.spawn(tag, folder, dataset, tokenizer, extra)
        print(f"Started. When it's done (modal.com/apps), download it with:\n"
              f"  venv/bin/modal run cloud/modal_profile.py --fetch {folder}")
        return
    ok, files = profile_remote.remote(tag, folder, dataset, tokenizer, extra)
    save(folder, files)
    print("Done." if ok else f"The run crashed: see the _log.txt file")


def save(folder, files):
    out = PROFILES / folder
    out.mkdir(parents=True, exist_ok=True)
    for fname, data in files.items():
        (out / fname).write_bytes(data)
        print(f"Saved {out / fname}")


SHORT = {"context": "ctx", "batch-size": "b", "accumulation-steps": "acc", "memory-limit-gb": "cap",
         "no-compile": "nocompile", "timed-steps": "t", "steps": "steps"}


def settings_tag(extra):
    """['--context', '2048', '--no-compile'] -> '_ctx2048_nocompile'"""
    tag = ""
    for a in extra:
        if a.startswith("--"):
            key = a[2:]
            tag += "_" + SHORT.get(key, key.replace("-", ""))
        else:
            tag += a.rstrip("0").rstrip(".") if "." in a else a
    return tag
