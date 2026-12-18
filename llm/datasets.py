"""Where each dataset comes from and how its documents are split. Every data-prep script reads this
registry (on the Mac and on Modal), so a dataset is described in exactly one place.

To add a dataset, add an entry to DATASETS. The key is the folder name in data/datasets/ and the name
you train on (`pretrain.py new --dataset NAME` or `--dataset NAME:0.8,OTHER:0.2`).

Splits come from one of two places:
  splits   our split -> Hugging Face split, for datasets that ship their own (PG-19: train, validation)
  holdout  fractions of documents carved out of the Hugging Face train split, for datasets that only have
           train (FineWeb-Edu). A document goes to a held-out split by a hash of its id, so the choice
           doesn't depend on download order, works the same in parallel workers, never splits one
           document across splits, and doesn't move when more source files are added later.
"""
import hashlib
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    hf_name: Optional[str]                    # Hugging Face dataset; None = you put the text in text/ yourself
    hf_config: Optional[str] = None           # e.g. "sample-100BT"
    text_field: str = "text"
    splits: Dict[str, str] = field(default_factory=lambda: {"train": "train", "validation": "validation"})
    holdout: Optional[Dict[str, float]] = None  # e.g. {"validation": 0.0005, "test": 0.0005}: carved out of "train"
    id_field: Optional[str] = None            # stable per-document key for the holdout hash (None: hash the text)

    def __post_init__(self):
        if self.holdout is not None:
            assert set(self.splits) == {"train"}, "holdout carves splits out of train: give splits={'train': ...} only"
            assert sum(self.holdout.values()) < 1


DATASETS = {
    # no Hugging Face source: text/<split>/shakespeare_<split>_0000.txt were made by hand
    "shakespeare": DatasetSpec(hf_name=None),
    "pg19": DatasetSpec("emozilla/pg19"),
    # 100B GPT-2 tokens of educational web text. Only a train split, so validation and test are held out:
    # 0.05% of documents each, ~50M tokens each at the full 100BT (an eval reads ~0.2M).
    "fineweb_edu": DatasetSpec("HuggingFaceFW/fineweb-edu", hf_config="sample-100BT",
                               splits={"train": "train"}, id_field="id",
                               holdout={"validation": 0.0005, "test": 0.0005}),
}


def get_spec(dataset):
    if dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset!r}; add it to DATASETS in llm/datasets.py (known: {sorted(DATASETS)})")
    return DATASETS[dataset]


def output_splits(spec) -> List[str]:
    """The splits this dataset ends up with on disk."""
    return list(spec.splits) + (list(spec.holdout) if spec.holdout else [])


# ----------------------------------------------------------------------------------- holdout split

HOLDOUT_BUCKETS = 1_000_000


def holdout_split(key: str, holdout: Dict[str, float]) -> str:
    """'train' or one of the held-out splits, decided by a hash of the document's key."""
    h = int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big") % HOLDOUT_BUCKETS
    edge = 0.0
    for split, frac in holdout.items():
        edge += frac * HOLDOUT_BUCKETS
        if h < edge:
            return split
    return "train"


def split_of(row, spec, our_split):
    """The split a downloaded row belongs to. our_split is where its Hugging Face split maps to."""
    if spec.holdout is None:
        return our_split
    return holdout_split(row[spec.id_field] if spec.id_field else row[spec.text_field], spec.holdout)


# ---------------------------------------------------------------------------- Hugging Face streams

def open_stream(spec, hf_split):
    """The Hugging Face split as a streaming dataset: nothing is downloaded until you iterate."""
    from datasets import load_dataset
    if spec.hf_name is None:
        raise SystemExit("this dataset has no Hugging Face source (hf_name=None)")
    return load_dataset(spec.hf_name, spec.hf_config, split=hf_split, streaming=True)


def num_files(stream) -> int:
    """How many source files (parquet/json shards on the Hub) a stream reads. Each one is an independent
    unit of work: build_dataset.py and modal_data.py process them one at a time / in parallel."""
    return getattr(stream, "num_shards", None) or stream.n_shards


def sources(spec) -> List[Tuple[str, str]]:
    """(Hugging Face split, our split it maps to) pairs."""
    return [(hf, ours) for ours, hf in spec.splits.items()]


def iter_rows(spec, hf_split, file_index: Optional[int] = None, stream=None) -> Iterator[dict]:
    """The rows of one Hugging Face split, or of only its file_index-th source file."""
    stream = stream if stream is not None else open_stream(spec, hf_split)
    if file_index is not None:
        stream = stream.shard(num_shards=num_files(stream), index=file_index)
    return iter(stream)
