"""Writing token shards, and the bookkeeping that says what's been built.

Layout, per dataset and tokenizer (the same on the Mac and on the llm-data Modal Volume):
  datasets/<ds>/tokens/<tokenizer>/<split>/<ds>_<split>_<tag>_<k>.bin   uint16 token ids
  datasets/<ds>/tokens/<tokenizer>/done/<from>-<tag>.json               one per finished source

A "source" is one unit of work: one Hugging Face source file (a parquet file on the Hub) or one text file.
  <tag>   which file: f00012 = Hugging Face file 12, text0003 = text file 0003
  <from>  the split it was read from (the Hugging Face split, or the text/ folder)
  <k>     a source bigger than SHARD_TOKENS is cut into several .bin files: 0000, 0001, ...
e.g. FineWeb-Edu's file 12 gives fineweb_edu_train_f00012_0000.bin, fineweb_edu_validation_f00012_0000.bin
(its held-out documents) and done/train-f00012.json.

A source's done/ record says how many tokens and text bytes it produced per split, plus the tokenizer's
hash. It is written last, only once all of the source's shards are complete, so
  - a build that stopped can resume: sources with a done/ file are skipped,
  - parallel workers never write the same file (no shared meta.json to race on),
  - dataset_stats() gets bytes/token without needing the text on disk (100BT of text is ~450 GB).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

UINT16_MAX_VOCAB = 65536
SHARD_TOKENS = 100_000_000  # ~200 MB per .bin
EOT = "<|endoftext|>"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class ShardWriter:
    """Appends token arrays for one (split, source) and rolls over to a new .bin every SHARD_TOKENS.
    Files are written as .part and renamed when complete, so a crash never leaves a half shard that
    looks finished."""

    def __init__(self, out_dir: Path, prefix: str, shard_tokens: int = SHARD_TOKENS):
        self.out_dir, self.prefix, self.shard_tokens = out_dir, prefix, shard_tokens
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.k, self.f, self.in_file, self.tokens = 0, None, 0, 0
        for old in self.out_dir.glob(f"{prefix}_*"):  # a source that is rebuilt replaces its own shards
            old.unlink()

    def _path(self):
        return self.out_dir / f"{self.prefix}_{self.k:04d}.bin"

    def write(self, ids: np.ndarray):
        if self.f is None:
            self.f = open(self._path().with_suffix(".part"), "wb")
        ids.astype(np.uint16, copy=False).tofile(self.f)
        self.in_file += len(ids)
        self.tokens += len(ids)
        if self.in_file >= self.shard_tokens:
            self._finish_file()

    def _finish_file(self):
        self.f.close()
        self._path().with_suffix(".part").replace(self._path())
        self.f, self.in_file = None, 0
        self.k += 1

    def close(self):
        if self.f is not None:
            self._finish_file()


def source_name(read_from: str, tag: str) -> str:
    return f"{read_from}-{tag}"


def tag_of(source: str) -> str:
    return source.split("-", 1)[1]


def done_dir(tokens_root: Path) -> Path:
    return tokens_root / "done"


def is_done(tokens_root: Path, source: str) -> bool:
    return (done_dir(tokens_root) / f"{source}.json").exists()


def upgrade_names(tokens_root: Path, log=print):
    """Renames shards and records from the first version of this layout (Dec 10, 2026: done/train00012.json,
    <ds>_train_train00012_0000.bin, done/text-train-0003.json) to the current names. A no-op otherwise."""
    import re
    d = done_dir(tokens_root)
    for rec in sorted(d.glob("*.json")) if d.exists() else []:
        old = rec.stem
        m = re.fullmatch(r"([a-z_]+?)(\d{5})", old) or re.fullmatch(r"text-(.+)-(\d+)", old)
        if m is None:
            continue
        new_src = source_name(m.group(1), f"f{m.group(2)}") if not old.startswith("text-") \
            else source_name(m.group(1), f"text{m.group(2)}")
        for split_dir in (p for p in tokens_root.iterdir() if p.is_dir() and p.name != "done"):
            for b in split_dir.glob(f"*_{old}_*.bin"):
                b.rename(b.with_name(b.name.replace(f"_{old}_", f"_{tag_of(new_src)}_")))
        info = json.loads(rec.read_text())
        info["source"] = new_src
        (d / f"{new_src}.json").write_text(json.dumps(info, indent=1))
        rec.unlink()
        log(f"renamed {old} -> {new_src}")
    # first-version shards with no done/ record are from a source that was stopped part-way: delete them,
    # it gets rebuilt (under the new names), and leftovers would otherwise be read as extra training data
    for split_dir in (p for p in tokens_root.iterdir() if p.is_dir() and p.name != "done") if d.exists() else []:
        for b in split_dir.iterdir():
            if re.search(r"_[a-z]{2,}\d{5}_\d{4}\.(bin|part)$", b.name) or re.search(r"_text-.+-\d+_\d{4}\.(bin|part)$", b.name):
                b.unlink()
                log(f"deleted {b.name} (from an unfinished first-version source)")


def check_tokenizer(tokens_root: Path, tok_hash: str):
    """Every source of one tokens/<tokenizer>/ folder must have been made with the same tokenizer file."""
    for p in done_dir(tokens_root).glob("*.json"):
        if json.loads(p.read_text()).get("tokenizer_sha256") != tok_hash:
            raise SystemExit(f"{p} was made with a different {tokens_root.name}.json. Shards from two tokenizers "
                             f"would be mixed: save the changed tokenizer under a new name.")


def check_no_legacy_shards(tokens_root: Path):
    """Refuse to add to a folder holding shards that have no done/ records (made before Dec 10, 2026)."""
    if done_dir(tokens_root).exists() or not tokens_root.exists():
        return
    if any(tokens_root.rglob("*.bin")):
        raise SystemExit(f"{tokens_root} already has shards without done/ records (made by the old "
                         f"tokenize_dataset.py). Delete that folder, or tokenize with a different tokenizer name.")


def mark_done(tokens_root: Path, source: str, counts: dict, tok_hash: str):
    d = done_dir(tokens_root)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f"{source}.json.part"
    tmp.write_text(json.dumps({"source": source, "splits": counts, "tokenizer_sha256": tok_hash,
                               "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    tmp.replace(d / f"{source}.json")


def read_done(tokens_root: Path) -> dict:
    """{split: {"tokens", "text_bytes", "docs"}} summed over every finished source. Empty if none."""
    total = {}
    for p in sorted(done_dir(tokens_root).glob("*.json")):
        for split, c in json.loads(p.read_text())["splits"].items():
            t = total.setdefault(split, {"tokens": 0, "text_bytes": 0, "docs": 0})
            for k in t:
                t[k] += c.get(k, 0)
    return total


def eot_id(tokenizer):
    i = tokenizer.token_to_id(EOT)
    if i is None:
        raise SystemExit(f"the tokenizer has no {EOT} token")
    return i


def tokenize_rows(rows, route, text_field, tokenizer, tokens_root: Path, dataset: str, source: str,
                  tok_hash: str, batch_docs: int = 1000, log=print):
    """Encode documents into shards, with the end-of-text id after each one.

    rows   iterable of dicts (Hugging Face rows)
    route  row -> split name (see llm.datasets.split_of)
    source from source_name(), e.g. "train-f00012".
    Writes <split>/<dataset>_<split>_<tag>_<k>.bin and done/<source>.json. Returns the counts."""
    assert tokenizer.get_vocab_size() <= UINT16_MAX_VOCAB, "tokenizer too big for uint16 shards"
    eot = eot_id(tokenizer)
    writers, counts = {}, {}
    pending = {}  # split -> list of texts waiting to be encoded together

    def flush(split):
        texts = pending.pop(split, [])
        if not texts:
            return
        if split not in writers:
            writers[split] = ShardWriter(tokens_root / split, f"{dataset}_{split}_{tag_of(source)}")
        # encode_batch runs on all CPU cores (Rust threads); add_special_tokens is a no-op for GPT-2 BPE
        encs = tokenizer.encode_batch(texts)
        ids = np.fromiter((t for e in encs for t in (*e.ids, eot)), dtype=np.uint16,
                          count=sum(len(e.ids) + 1 for e in encs))
        writers[split].write(ids)
        c = counts.setdefault(split, {"tokens": 0, "text_bytes": 0, "docs": 0})
        c["tokens"] += len(ids)
        c["text_bytes"] += sum(len(t.encode("utf-8")) for t in texts)
        c["docs"] += len(texts)

    t0, n, last_log = time.time(), 0, time.time()
    pending_chars = {}
    for row in rows:
        split = route(row)
        pending.setdefault(split, []).append(row[text_field])
        pending_chars[split] = pending_chars.get(split, 0) + len(row[text_field])
        # 1000 web pages, or ~50 MB of text (a few hundred PG-19 books), per encode_batch call
        if len(pending[split]) >= batch_docs or pending_chars[split] >= 50_000_000:
            flush(split)
            pending_chars[split] = 0
        n += 1
        if time.time() - last_log > 60:  # by time, not doc count: PG-19 has only ~28k (book-sized) docs
            last_log = time.time()
            tok = sum(c["tokens"] for c in counts.values())
            log(f"  {source}: {n:,} docs, {tok / 1e6:,.0f}M tokens, {tok / (time.time() - t0) / 1e6:.2f}M tok/s")
    for split in list(pending):
        flush(split)
    for w in writers.values():
        w.close()
    mark_done(tokens_root, source, counts, tok_hash)
    return counts
