"""Sampling speed and correctness on a Modal GPU: sample.py's KV-cached decode (default CUDA graph, and
--compile) vs an uncached reference.

Run from the LLM folder with your venv:
  venv/bin/modal run cloud/modal_decode_bench.py

Uses random weights with the GQA preset's shapes (timing doesn't depend on the weights), so nothing is
uploaded. Uses the same per-GPU Triton and Inductor cache folders on the llm-data volume as modal_sample.py,
so a second run shows how much of the autotuning and compiling is saved. Reports:
  - the first FlashAttention call at two lengths (autotuning, or a saved result),
  - startup of each decode mode (graph capture; compile, or a load from Inductor's cache),
  - greedy tokens vs. an uncached reference (recompute the whole window every token), with the step
    and top-2 logit gap where they first differ,
  - warm tokens/s for both.
Earlier versions of this script compared eager / hand-written CUDA graph modes: see experiments.md, Dec 12.
"""
import time
from pathlib import Path

import modal

GPU = "RTX-PRO-6000"  # what modal_sample.py uses
LLM = Path(__file__).resolve().parent.parent
REMOTE_LLM = "/root/LLM"
DATA_VOL = "/vol"
data_volume = modal.Volume.from_name("llm-data")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "tokenizers")
    .env({"TRITON_DEFAULT_FP_FUSION": "1"})
    .env({"PYTHONPATH": f"{REMOTE_LLM}:{REMOTE_LLM}/scripts"})
    .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py")
    .add_local_dir(LLM / "scripts", f"{REMOTE_LLM}/scripts", ignore=lambda p: p.suffix != ".py")
)
app = modal.App("llm-decode-bench", image=image)


@app.function(gpu=GPU, timeout=1800, volumes={DATA_VOL: data_volume})
def bench(preset: str):
    import os
    import subprocess
    gpu_name, driver = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                      capture_output=True, text=True).stdout.strip().splitlines()[0].split(", ")
    gpu_dir = "".join(c if c.isalnum() else "_" for c in gpu_name)
    for var, folder, sub in (("TRITON_CACHE_DIR", "triton_cache", gpu_dir),
                             ("TORCHINDUCTOR_CACHE_DIR", "inductor_cache", gpu_dir),
                             ("CUDA_CACHE_PATH", "cuda_cache", f"{gpu_dir}_driver{driver}")):  # JIT cache is per driver
        path = Path(DATA_VOL) / folder / sub
        path.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(path)
    os.environ["CUDA_CACHE_MAXSIZE"] = str(4 * 2**30)
    t_start = time.time()

    import torch
    import triton
    from torch._dynamo.utils import counters
    from llm import flash_attention
    from llm.config import PRESETS
    from llm.model import Transformer
    import sample  # scripts/sample.py

    dev = torch.device("cuda")
    cfg = PRESETS[preset]
    cfg.vocab = 50262
    torch.manual_seed(0)
    model = Transformer(cfg).to(dev).eval()
    print(f"preset {preset}: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, {gpu_name}, "
          f"driver {driver}, torch {torch.__version__}, triton {triton.__version__}")

    print("\nfirst FlashAttention call per length bucket (autotune, or a saved result):")
    for C in (10, 1000):
        q = torch.randn(1, cfg.heads, C, cfg.head_size, device=dev)
        torch.cuda.synchronize(); t = time.time()
        flash_attention.flash_attention(q, q, q)
        torch.cuda.synchronize()
        print(f"  length {C:4d}: {time.time() - t:6.2f} s")

    rec = {}
    current = {"mode": None}
    def greedy(logits, temperature, top_p):
        rec.setdefault(current["mode"], []).append(logits.float().clone())
        return logits.argmax().view(1)
    sample.next_token = greedy

    @torch.inference_mode()
    def uncached(tokens, n_new, context=1024):
        for _ in range(n_new):
            logits = model(tokens[:, -context:])[0, -1, :]
            tokens = torch.cat((tokens, greedy(logits, 1.0, None).view(1, 1)), dim=1)
        return tokens

    torch.cuda.synchronize(); t = time.time()
    decoders = {"graph": sample.GraphedDecode(model, 1, 1024)}
    torch.cuda.synchronize(); t_graph = time.time() - t
    decoders["compile"] = sample.compiled_decoder(model)

    def run(mode, n_new, prompt_len):
        current["mode"] = mode
        torch.manual_seed(1)
        prompt = torch.randint(0, 50262, (1, prompt_len), device=dev)
        torch.cuda.synchronize(); t = time.time()
        if mode == "uncached":
            out = uncached(prompt, n_new)
        else:
            out = sample.generate(model, decoders[mode], prompt, n_new, 1024, 1.0, None)
        torch.cuda.synchronize()
        return time.time() - t, out

    first_graph, _ = run("graph", 20, 10)
    counters.clear()
    first, _ = run("compile", 20, 10)
    print(f"\nstartup: CUDA graph capture {t_graph:.1f} s, first graph generate() {first_graph:.2f} s; "
          f"first --compile generate() {first:.1f} s (compiles or loads), graph breaks {sum(counters['graph_break'].values())}")
    print(f"time from process start to here: {time.time() - t_start:.1f} s")
    data_volume.commit()

    for n_new, prompt_len in ((300, 10), (100, 1000)):
        for mode in ("graph", "compile"):
            rec.clear()
            _, a = run("uncached", n_new, prompt_len)
            _, b = run(mode, n_new, prompt_len)
            ra, rb = rec["uncached"], rec[mode]
            diff = next((i for i, (x, y) in enumerate(zip(ra, rb)) if x.argmax() != y.argmax()), None)
            upto = diff if diff is not None else len(ra)
            line = (f"\n{mode}, {prompt_len}-token prompt + {n_new} tokens: same tokens {torch.equal(a, b)}, "
                    f"max logit diff {max((x - y).abs().max().item() for x, y in zip(ra[:upto], rb[:upto])):.1e} "
                    f"before the first differing token (step {diff})")
            if diff is not None:
                top2 = ra[diff].topk(2).values
                line += f"; top-2 logit gap there {(top2[0] - top2[1]).item():.1e}"
            print(line)

    print("\nwarm speed (second call), 10-token prompt:")
    recompiles_before = sum(counters["recompiles"].values())
    for n in (200, 1000):
        for mode in ("uncached", "graph", "compile"):
            run(mode, n, 10); rec.clear()
            s, _ = run(mode, n, 10); rec.clear()
            print(f"  {n:4d} tokens, {mode:8s}: {s:6.2f} s = {n/s:6.0f} tok/s")
    print(f"recompiles during the speed runs: {sum(counters['recompiles'].values()) - recompiles_before}")
    data_volume.commit()


@app.local_entrypoint()
def main(preset: str = "GQA"):
    t = time.time()
    bench.remote(preset)
    print(f"\ntotal including Modal container start: {time.time() - t:.1f}s")
