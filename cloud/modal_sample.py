"""Run sample.py on a Modal GPU (the Triton FlashAttention kernel needs CUDA, so sampling can't run on the Mac).

Run from the LLM folder with your venv:
  venv/bin/modal run cloud/modal_sample.py --args "runs/scaled_residual_init --prompt 'It was the best of times' --seed 1"
  venv/bin/modal run cloud/modal_sample.py --args "runs/gpt2_small --prompt 'Once upon a time' --num-samples 3"
  venv/bin/modal run cloud/modal_sample.py --args "runs/big_d1344 --draft runs/sw_scale_d384_C3e+17 --prompt 'The sun' --num-samples 3"
  venv/bin/modal run cloud/modal_sample.py --args "..." --profile        # cProfile: where the time goes
  venv/bin/modal run cloud/modal_sample.py --args "..." --env "TRITON_PRINT_AUTOTUNING=1 TORCH_LOGS=recompiles"

--args goes to sample.py exactly as you'd type it locally. Pass --prompt: there's no keyboard on Modal.
The checkpoint path is read from the "llm-runs" volume (where modal_train.py saves runs). If the run is only
on your Mac (e.g. trained on the 5070), its checkpoint file is uploaded to the volume first.
--profile runs sample.py under cProfile and prints the 30 most expensive functions (cumulative time),
and saves the raw stats to profiles/<time>_sample.prof on your Mac (open with snakeviz or pstats).
"""
import shlex
import sys
import time
from pathlib import Path

import modal

GPU = "RTX-PRO-6000"
LLM = Path(__file__).resolve().parent.parent
SCRIPTS = LLM / "scripts"

REMOTE_LLM = "/root/LLM"  # same layout as your folder, so sample.py finds runs/ and data/ by itself
DATA_VOL = "/vol"
data_volume = modal.Volume.from_name("llm-data")
runs_volume = modal.Volume.from_name("llm-runs", create_if_missing=True)

# Same image as modal_train.py / modal_profile.py, plus tokenizers (sample.py decodes text)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "matplotlib", "tokenizers==1.0.0")
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .env({"PYTHONPATH": REMOTE_LLM})  # so `import llm` works, like `pip install -e .` on your Mac
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
    .add_local_dir(SCRIPTS, f"{REMOTE_LLM}/scripts", ignore=lambda p: p.suffix != ".py")
)
app = modal.App("llm-sample", image=image)


@app.function(gpu=GPU, timeout=3600, volumes={DATA_VOL: data_volume, f"{REMOTE_LLM}/runs": runs_volume})
def sample(args: list[str], env: dict[str, str], profile: bool):
    import os
    import subprocess

    # Link the volume's tokenizers/ to data/tokenizers, so the tokenizer path stored in the checkpoint
    # ("data/tokenizers/gpt2.json") resolves.
    data = Path(REMOTE_LLM) / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "tokenizers").symlink_to(Path(DATA_VOL) / "tokenizers")

    # Keep three caches on the data volume, one folder per GPU type, so only the first run on a GPU type
    # pays for them: Triton's (compiled kernels + FlashAttention autotune results), Inductor's (the
    # compiled decode step, per model size), and the CUDA driver's JIT cache (PyTorch kernels that ship as
    # PTX get compiled on first use: ~13 s of startup on the RTX PRO 6000 without it, ~1 s with it).
    # The JIT cache is only valid for one driver version and Modal hosts run different ones, so it gets a
    # folder per driver too; otherwise hosts with different drivers keep wiping each other's cache.
    gpu_name, driver = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.strip().splitlines()[0].split(", ")
    gpu_dir = "".join(c if c.isalnum() else "_" for c in gpu_name)
    triton_cache = Path(DATA_VOL) / "triton_cache" / gpu_dir
    inductor_cache = Path(DATA_VOL) / "inductor_cache" / gpu_dir
    cuda_cache = Path(DATA_VOL) / "cuda_cache" / f"{gpu_dir}_driver{driver}"
    for folder in (triton_cache, inductor_cache, cuda_cache):
        folder.mkdir(parents=True, exist_ok=True)
    env = {"TRITON_CACHE_DIR": str(triton_cache), "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
           "CUDA_CACHE_PATH": str(cuda_cache), "CUDA_CACHE_MAXSIZE": str(4 * 2**30), **env}

    cmd = [sys.executable, "-u"]
    if profile:
        cmd += ["-m", "cProfile", "-o", "/tmp/sample.prof"]
    cmd += ["scripts/sample.py", *args]
    t = time.time()
    code = subprocess.run(cmd, cwd=REMOTE_LLM, env={**os.environ, **env}).returncode
    print(f"\nsample.py exited with code {code} after {time.time() - t:.1f} s (including model load)", flush=True)
    data_volume.commit()  # save new Triton / Inductor / CUDA cache entries

    if not profile or code != 0:
        return code, None
    import pstats
    pstats.Stats("/tmp/sample.prof").sort_stats("cumulative").print_stats(30)
    return code, Path("/tmp/sample.prof").read_bytes()


def ensure_on_volume(checkpoint: str):
    """If the checkpoint is a local runs/... path that isn't on the llm-runs volume yet, upload that file."""
    local = LLM / checkpoint
    if not checkpoint.startswith("runs/") or not local.exists():
        return
    file = local / "final.pt" if local.is_dir() else local
    remote = "/" + str(file.relative_to(LLM / "runs"))
    try:
        runs_volume.listdir(remote)
        return  # already there
    except Exception:
        pass
    print(f"Uploading {file} to the llm-runs volume ({file.stat().st_size / 1e6:,.0f} MB)...", flush=True)
    with runs_volume.batch_upload() as batch:
        batch.put_file(file, remote)


@app.local_entrypoint()
def main(args: str, env: str = "", profile: bool = False, gpu: str = GPU):
    argv = shlex.split(args)
    if "--prompt" not in argv:
        raise SystemExit("add --prompt '...' to --args: sample.py can't ask for one on Modal")
    ensure_on_volume(argv[0])
    if "--draft" in argv:
        ensure_on_volume(argv[argv.index("--draft") + 1])
    env_vars = dict(kv.split("=", 1) for kv in shlex.split(env))
    fn = sample if gpu == GPU else sample.with_options(gpu=gpu)
    code, prof = fn.remote(argv, env_vars, profile)
    if prof:
        out = LLM / "profiles" / f"{time.strftime('%Y-%m-%d_%H%M')}_sample.prof"
        out.write_bytes(prof)
        print(f"Saved {out}")
