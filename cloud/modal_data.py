"""Build datasets on the Modal Volume "llm-data", inside Modal, instead of uploading them from the Mac.

The Volume has the same layout as data/:
  /tokenizers/<tokenizer>.json
  /datasets/<dataset>/text/<split>/*.txt                        (older builds only; new builds keep no text)
  /datasets/<dataset>/tokens/<tokenizer>/<split>/<dataset>_<split>_f<file>_<k>.bin   (uint16)
  /datasets/<dataset>/tokens/<tokenizer>/done/<hf split>-f<file>.json              (one per finished source file; see llm/shards.py)

Steps:
  build      1. your local data/tokenizers/<tokenizer>.json is uploaded to /tokenizers/ if it isn't there yet
             2. every source file of the Hugging Face dataset (a parquet file on the Hub) is streamed and
                tokenized straight into shards by its own container, many in parallel (build_dataset.py's
                loop). No text is written. Validation/test are held out as llm/datasets.py says.
             Source files that already have a done/ record are skipped, so a stopped build resumes, and
             --max-files can be raised later to add data without moving any document between splits.
  download   copy the token shards (and done/ records) to data/datasets/<dataset>/tokens/<tokenizer>/ on your
             Mac. --max-files N: only the shards of the first N source files (FineWeb-Edu 100BT is ~200 GB).
  verify     same shards as yours?
  list       what's on the Volume, with token counts
  migrate    one-off: the pre-Dec-10 layout -> the current one
  fix-migrate  one-off: undo migrate's tokenizer mix-up (Shakespeare's tokenizer was saved as pg19_bpe50k)

Run from the LLM folder with your venv:
  venv/bin/modal run --detach cloud/modal_data.py --step build --dataset fineweb_edu --tokenizer gpt2 --max-files 10
  venv/bin/modal run --detach cloud/modal_data.py --step build --dataset pg19 --tokenizer gpt2
  venv/bin/modal run cloud/modal_data.py --step download --dataset fineweb_edu --tokenizer gpt2 --max-files 2
  venv/bin/modal run cloud/modal_data.py --step verify --dataset pg19 --tokenizer gpt2
  venv/bin/modal run cloud/modal_data.py --step list

--detach + --step build: the build keeps running on Modal after the command exits (follow it at modal.com/apps).
To stop a build, stop the whole app (`venv/bin/modal app stop llm-data`, or Stop on the app's page): stopping one
container only makes Modal rerun its file on a new one, because the build is still waiting for it. Rerunning
--step build later resumes where it stopped.
A tokenizer name always means one file: if /tokenizers/<name>.json on the Volume differs from your local
copy, build stops instead of overwriting it, because shards already made with it would no longer match.
Save a changed tokenizer under a new name.

Start FineWeb-Edu with --max-files 1 and look at the tok/s in the log to estimate the time and cost of more.
"""
import hashlib
import re
from pathlib import Path

import modal

LLM = Path(__file__).resolve().parent.parent
LOCAL_DATA = LLM / "data"
REMOTE_LLM = "/root/LLM"
VOL = "/vol"
volume = modal.Volume.from_name("llm-data", create_if_missing=True)

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("datasets", "tokenizers==1.0.0", "numpy", "pyarrow")
         .env({"PYTHONPATH": REMOTE_LLM})  # so `import llm` works (llm/datasets.py, llm/shards.py)
         .add_local_dir(LLM / "llm", f"{REMOTE_LLM}/llm", ignore=lambda p: p.suffix != ".py"))
app = modal.App("llm-data", image=image)


def dataset_dir(dataset):
    return Path(VOL) / "datasets" / dataset


def tokenizer_file(tokenizer):
    return Path(VOL) / "tokenizers" / f"{tokenizer}.json"


# --------------------------------------------------------------------------------- 2. tokenizer

def upload_tokenizer(tokenizer):
    """data/tokenizers/<tokenizer>.json -> /tokenizers/ on the Volume, unless the Volume already has it."""
    local = LOCAL_DATA / "tokenizers" / f"{tokenizer}.json"
    if not local.exists():
        raise SystemExit(f"no tokenizer at {local}")
    remote = remote_file_hash.remote(f"tokenizers/{tokenizer}.json")
    if remote is None:
        with volume.batch_upload() as b:
            b.put_file(str(local), f"/tokenizers/{tokenizer}.json")
        print(f"uploaded {local.name} to the volume", flush=True)
    elif remote != sha256(local):
        raise SystemExit(f"/tokenizers/{tokenizer}.json on the volume differs from {local}. "
                         f"Shards made with the volume's copy would no longer match it: "
                         f"save your tokenizer under a new name instead.")


# ----------------------------------------------------------------------------------- 3. build

@app.function(volumes={VOL: volume}, timeout=3 * 3600, cpu=8, memory=16384,
              max_containers=16)  # at most 16 files at once: gentle on the Hub, and enough to finish 100BT in hours
def build_file(dataset: str, tokenizer_name: str, hf_split: str, index: int):
    """One Hugging Face source file -> token shards (build_dataset.py's loop, for one file)."""
    from tokenizers import Tokenizer
    from llm.datasets import get_spec, iter_rows, split_of
    from llm.shards import sha256, tokenize_rows, is_done, source_name
    volume.reload()
    spec = get_spec(dataset)
    our_split = {hf: ours for ours, hf in spec.splits.items()}[hf_split]
    tokens_root = dataset_dir(dataset) / "tokens" / tokenizer_name
    source = source_name(hf_split, f"f{index:05d}")  # e.g. train-f00012
    if is_done(tokens_root, source):
        return source, None
    tokenizer = Tokenizer.from_file(str(tokenizer_file(tokenizer_name))).compile()
    counts = tokenize_rows(iter_rows(spec, hf_split, index), lambda row: split_of(row, spec, our_split),
                           spec.text_field, tokenizer, tokens_root, dataset, source,
                           sha256(tokenizer_file(tokenizer_name)), log=lambda m: print(m, flush=True))
    volume.commit()
    return source, counts


@app.function(volumes={VOL: volume}, timeout=24 * 3600)
def build(dataset: str, tokenizer: str, max_files: int = 0):
    """Runs from inside Modal, so it keeps going after your terminal closes (with --detach)."""
    from llm.datasets import get_spec, open_stream, num_files, sources
    from llm.shards import sha256, is_done, check_tokenizer, check_no_legacy_shards, source_name, upgrade_names
    volume.reload()
    if not tokenizer_file(tokenizer).exists():
        raise SystemExit(f"no /tokenizers/{tokenizer}.json on the volume")
    spec = get_spec(dataset)
    tokens_root = dataset_dir(dataset) / "tokens" / tokenizer
    check_no_legacy_shards(tokens_root)
    upgrade_names(tokens_root, log=lambda m: print(m, flush=True))
    volume.commit()
    check_tokenizer(tokens_root, sha256(tokenizer_file(tokenizer)))
    jobs = []
    for hf_split, _ in sources(spec):
        n = num_files(open_stream(spec, hf_split))
        todo = [i for i in range(min(n, max_files) if max_files else n)
                if not is_done(tokens_root, source_name(hf_split, f"f{i:05d}"))]
        print(f"{dataset} {hf_split}: {n} source files; building {len(todo)} "
              f"(of the first {min(n, max_files) if max_files else n})", flush=True)
        jobs += [(dataset, tokenizer, hf_split, i) for i in todo]
    totals = {}
    if not jobs:  # an empty starmap never returns, which left this container running
        print(f"nothing to build: /datasets/{dataset}/tokens/{tokenizer}/ is up to date", flush=True)
        return
    for source, counts in build_file.starmap(jobs, order_outputs=False):
        for split, c in (counts or {}).items():
            totals[split] = totals.get(split, 0) + c["tokens"]
        print(f"{source}: " + ", ".join(f"{s} {c['tokens']:,}" for s, c in sorted((counts or {}).items())), flush=True)
    print(f"done: {len(jobs)} source files, " + ", ".join(f"{s} {t:,} tokens" for s, t in sorted(totals.items()))
          + f" -> /datasets/{dataset}/tokens/{tokenizer}/", flush=True)


# ------------------------------------------------------------------------- 4. download, verify

@app.function(volumes={VOL: volume}, timeout=1800)
def remote_hashes(dataset: str, tokenizer: str):
    volume.reload()
    root = dataset_dir(dataset) / "tokens" / tokenizer
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.bin"))}


@app.function(volumes={VOL: volume}, timeout=600)
def remote_file_hash(rel: str):
    volume.reload()
    p = Path(VOL) / rel
    return sha256(p) if p.exists() else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(dataset, tokenizer):
    local_tok = LOCAL_DATA / "tokenizers" / f"{tokenizer}.json"
    remote_tok = remote_file_hash.remote(f"tokenizers/{tokenizer}.json")
    print(f"{tokenizer}.json:", "same" if local_tok.exists() and sha256(local_tok) == remote_tok else "DIFFERENT")
    local_root = LOCAL_DATA / "datasets" / dataset / "tokens" / tokenizer
    local = {str(p.relative_to(local_root)): p for p in sorted(local_root.rglob("*.bin"))}
    remote = remote_hashes.remote(dataset, tokenizer)
    missing = sorted(set(local) - set(remote))
    extra = sorted(set(remote) - set(local))
    differ = [name for name in sorted(set(local) & set(remote)) if sha256(local[name]) != remote[name]]
    print(f"{len(local)} local shards, {len(remote)} on the volume: "
          f"{len(missing)} missing, {len(extra)} extra, {len(differ)} different")
    for name in (missing + extra + differ)[:20]:
        print("  ", name)
    print("IDENTICAL to your local shards." if not (missing or extra or differ) else "NOT identical: see above.")


def download(dataset, tokenizer, max_files=0):
    """Volume shards -> data/datasets/<dataset>/tokens/<tokenizer>/ on your Mac. max_files: only the shards
    (and done/ records) of the first N source files of each split. Files already here with the same size
    are skipped, so an interrupted download can be rerun."""
    from llm.shards import upgrade_names
    root = f"/datasets/{dataset}/tokens/{tokenizer}"
    # files downloaded under the first version's names are renamed here first, so they're skipped below
    # instead of being downloaded a second time under the new names (which would duplicate training data)
    local_root = LOCAL_DATA / "datasets" / dataset / "tokens" / tokenizer
    if local_root.exists():
        upgrade_names(local_root)
    names = [e.path for e in volume.listdir(root, recursive=True)
             if e.path.endswith(".bin") or e.path.endswith(".json")]
    if not names:
        raise SystemExit(f"no shards in {root} on the volume")
    if max_files:
        # done/<from>-<tag>.json, where the tag ends in the file index (f00012, text0003); shards carry the tag
        def wanted(source):
            m = re.search(r"(\d+)$", source)
            return m is None or int(m.group(1)) < max_files
        keep = {Path(n).stem for n in names if "/done/" in n and wanted(Path(n).stem)}
        tags = {s.split("-", 1)[-1] for s in keep}
        names = [n for n in names if (Path(n).stem in keep if "/done/" in n
                                      else any(f"_{t}_" in Path(n).name for t in tags))]
    sizes = {e.path: e.size for e in volume.listdir(root, recursive=True)}
    gb = sum(sizes.get(n, 0) for n in names) / 1e9
    print(f"{len(names)} files, {gb:.1f} GB", flush=True)
    for name in names:
        dst = LOCAL_DATA / name.lstrip("/")
        if dst.exists() and dst.stat().st_size == sizes.get(name):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        with open(tmp, "wb") as f:
            for chunk in volume.read_file(name):
                f.write(chunk)
        tmp.replace(dst)  # a cut-off download never leaves a half-written shard behind
        print(f"Saved {dst}")


@app.function(volumes={VOL: volume}, timeout=600)
def volume_summary():
    """What's on the Volume: tokenizers, and per dataset/tokenizer the tokens per split."""
    from llm.shards import read_done
    volume.reload()
    lines = [f"/tokenizers/{p.name}" for p in sorted((Path(VOL) / "tokenizers").glob("*.json"))]
    for ds in sorted((Path(VOL) / "datasets").iterdir()) if (Path(VOL) / "datasets").exists() else []:
        lines.append(f"/datasets/{ds.name}" + ("  (has text/)" if (ds / "text").exists() else ""))
        for tok in sorted((ds / "tokens").iterdir()) if (ds / "tokens").exists() else []:
            done = read_done(tok)
            if done:
                n_src = len(list((tok / "done").glob("*.json")))
                lines.append(f"   tokens/{tok.name}: {n_src} source files, " + ", ".join(
                    f"{s} {c['tokens'] / 1e9:.3f}B" for s, c in sorted(done.items())))
            else:
                gb = sum(f.stat().st_size for f in tok.rglob("*.bin")) / 1e9
                lines.append(f"   tokens/{tok.name}: {gb / 2:.3f}B tokens (older build, no done/ records)")
    return "\n".join(lines)


# -------------------------------------------------------------------------- one-off migration

@app.function(volumes={VOL: volume}, timeout=3 * 3600)
def migrate(old_tokenizer: str):
    """Old layout (/<dataset>/text, /<dataset>/tokens/<split>, /<dataset>/tokenizer.json) -> the new one.
    The old tokenizer and its shards are kept, under the name old_tokenizer.
    Bug (fixed Dec 10): every old dataset's tokenizer.json was moved to the same /tokenizers/<old_tokenizer>.json,
    so Shakespeare's 2k tokenizer replaced PG-19's. It now refuses to overwrite; see fix_migrate()."""
    import shutil
    volume.reload()
    root = Path(VOL)
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name in ("datasets", "tokenizers", "profiles"):
            continue
        new = root / "datasets" / d.name
        if (d / "text").exists():
            new.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d / "text"), str(new / "text"))
            print(f"/{d.name}/text -> /datasets/{d.name}/text", flush=True)
        if (d / "tokens").exists():
            (new / "tokens").mkdir(parents=True, exist_ok=True)
            shutil.move(str(d / "tokens"), str(new / "tokens" / old_tokenizer))
            print(f"/{d.name}/tokens -> /datasets/{d.name}/tokens/{old_tokenizer}", flush=True)
        if (d / "tokenizer.json").exists():
            (root / "tokenizers").mkdir(exist_ok=True)
            if (root / "tokenizers" / f"{old_tokenizer}.json").exists():
                raise SystemExit(f"/tokenizers/{old_tokenizer}.json already exists: not overwriting it with "
                                 f"/{d.name}/tokenizer.json")
            shutil.move(str(d / "tokenizer.json"), str(root / "tokenizers" / f"{old_tokenizer}.json"))
            print(f"/{d.name}/tokenizer.json -> /tokenizers/{old_tokenizer}.json", flush=True)
        if not any(d.iterdir()):
            d.rmdir()
    volume.commit()


@app.function(volumes={VOL: volume}, timeout=600)
def fix_migrate():
    """Undo the migrate bug: /tokenizers/pg19_bpe50k.json is Shakespeare's 2,000-token tokenizer (it overwrote
    PG-19's), and Shakespeare's shards sit in /datasets/shakespeare/tokens/pg19_bpe50k. Both are renamed to
    shakespeare_bpe2k. The PG-19 shards in /datasets/pg19/tokens/pg19_bpe50k are left alone, but their
    tokenizer is gone, so they can't be trained on: delete them when you like
    (venv/bin/modal volume rm -r llm-data /datasets/pg19/tokens/pg19_bpe50k)."""
    from tokenizers import Tokenizer
    volume.reload()
    root = Path(VOL)
    tok, new_tok = root / "tokenizers" / "pg19_bpe50k.json", root / "tokenizers" / "shakespeare_bpe2k.json"
    if tok.exists():
        n = Tokenizer.from_file(str(tok)).compile().get_vocab_size()
        if n > 2000:
            raise SystemExit(f"/tokenizers/pg19_bpe50k.json has {n:,} tokens, so it isn't Shakespeare's: leaving it")
        if new_tok.exists():
            raise SystemExit("/tokenizers/shakespeare_bpe2k.json already exists")
        tok.rename(new_tok)
        print(f"/tokenizers/pg19_bpe50k.json ({n:,} tokens) -> /tokenizers/shakespeare_bpe2k.json", flush=True)
    shards, new_shards = (root / "datasets" / "shakespeare" / "tokens" / t for t in ("pg19_bpe50k", "shakespeare_bpe2k"))
    if shards.exists() and not new_shards.exists():
        shards.rename(new_shards)
        print("/datasets/shakespeare/tokens/pg19_bpe50k -> /datasets/shakespeare/tokens/shakespeare_bpe2k", flush=True)
    volume.commit()


@app.local_entrypoint()
def main(step: str = "build", dataset: str = "pg19", tokenizer: str = "gpt2", max_files: int = 0,
         old_tokenizer: str = "pg19_bpe50k"):
    if step == "build":
        upload_tokenizer(tokenizer)
        # spawn + --detach: the build keeps running on Modal after this command exits
        call = build.spawn(dataset, tokenizer, max_files)
        print(f"Build started ({call.object_id}). Follow it at modal.com/apps. When it's done:\n"
              f"  venv/bin/modal run cloud/modal_data.py --step download --dataset {dataset} --tokenizer {tokenizer}")
    elif step == "download":
        download(dataset, tokenizer, max_files)
    elif step == "verify":
        verify(dataset, tokenizer)
    elif step == "list":
        print(volume_summary.remote())
    elif step == "migrate":
        migrate.remote(old_tokenizer)
    elif step == "fix-migrate":
        fix_migrate.remote()
    else:
        raise SystemExit(f"unknown step {step!r}")
