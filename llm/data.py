"""Token shards -> batches, evaluation windows and dataset stats, for one dataset or a mixture.

A run trains on a mixture: TrainConfig.dataset is "pg19" (one dataset) or "fineweb_edu:0.8,pg19:0.2"
(see config.parse_mixture). Every dataset in it must have been tokenized with the same tokenizer.
"""
from dataclasses import dataclass
from typing import Dict, List

import torch
import numpy as np

from .paths import DATA_PATH, TOKENIZER_PATH, tokenizer_path  # noqa: F401  (data.tokenizer_path is used by scripts)
from .shards import read_done


def tokens_dir(dataset, tokenizer):
    return DATA_PATH / dataset / 'tokens' / tokenizer


def load_split(dataset, tokenizer, split):
    """Memory-mapped shards of one split (nothing is read until it's indexed)."""
    paths = sorted((tokens_dir(dataset, tokenizer) / split).glob(f"{dataset}_{split}_*.bin"))
    return [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]


def get_shards(dataset,tokenizer):
    shards = load_split(dataset, tokenizer, 'train')
    shards_val = load_split(dataset, tokenizer, 'validation')
    train_shard_sizes = torch.tensor([len(s) for s in shards], dtype=torch.float)
    return shards, shards_val, train_shard_sizes


@dataclass
class Source:
    """One dataset of a mixture."""
    name: str
    weight: float
    train: list
    val: list
    train_sizes: torch.Tensor   # tokens per train shard: a shard is picked with probability ∝ its size

    @property
    def train_tokens(self):
        return int(self.train_sizes.sum().item())


def load_mixture(mixture: Dict[str, float], tokenizer) -> List[Source]:
    sources = []
    for name, weight in mixture.items():
        train, val, sizes = get_shards(name, tokenizer)
        if not train or not val:
            raise SystemExit(f"no train/validation shards in {tokens_dir(name, tokenizer)}: "
                             f"tokenize {name} with the {tokenizer} tokenizer first")
        sources.append(Source(name, weight, train, val, sizes))
    return sources


def token_batches(shards, context, batch_size,shard_sizes,device):
    seq_len = context + 1
    shard = shards[torch.multinomial(shard_sizes, 1).item()]
    idx = torch.randint(len(shard) - seq_len, (batch_size,1))
    x = torch.stack([torch.from_numpy(shard[i : i + seq_len].astype(np.int64)) for i in idx]).to(device)
    return x[:,:-1], x[:,1:]


def mixture_batches(sources: List[Source], context, batch_size, device):
    """A micro-batch from a mixture. Each row picks its dataset by mixture weight, then a shard by size,
    then a random window, so every batch holds roughly the target ratio.
    With a single dataset this is exactly token_batches (same draws, same batches as before mixtures)."""
    if len(sources) == 1:
        s = sources[0]
        return token_batches(s.train, context, batch_size, s.train_sizes, device)
    seq_len = context + 1
    which = torch.multinomial(torch.tensor([s.weight for s in sources]), batch_size, replacement=True)
    rows = []
    for d in which.tolist():
        s = sources[d]
        shard = s.train[torch.multinomial(s.train_sizes, 1).item()]
        i = torch.randint(len(shard) - seq_len, (1,)).item()
        rows.append(torch.from_numpy(shard[i : i + seq_len].astype(np.int64)))
    x = torch.stack(rows).to(device)
    return x[:,:-1], x[:,1:]


def get_seqs(shards, num_seqs, context,device):
    seq_len = context + 1
    valid_starts = np.array([max(0, len(s) - seq_len + 1) for s in shards], dtype=np.int64)
    cum_starts = np.cumsum(valid_starts)
    
    global_idx = np.linspace(0, cum_starts[-1] - 1, num=num_seqs, dtype=np.int64)
    
    shard_ids = np.searchsorted(cum_starts, global_idx, side="right")
    shard_bases = np.concatenate([[0], cum_starts[:-1]])  
    local_starts = global_idx - shard_bases[shard_ids]
    
    eval_chunks = [
        torch.from_numpy(shards[s_id][start : start + seq_len].astype(np.int64))
        for s_id, start in zip(shard_ids, local_starts)
    ]
    x = torch.stack(eval_chunks).to(device)
    return x[:,:-1], x[:,1:]


def dataset_stats(dataset,tokenizer):
    """Token counts and bytes of text per token for each split.
    From the build records in tokens/<tokenizer>/done/ when there are any (FineWeb-Edu keeps no text),
    else from file sizes (tokens are uint16, so 2 bytes each on disk; text is whatever is in text/)."""
    root = DATA_PATH / dataset
    done = read_done(tokens_dir(dataset, tokenizer))
    stats = {}
    for split in ("train", "validation", "test"):
        if done:
            if split not in done:
                continue
            tokens, text_bytes = done[split]["tokens"], done[split]["text_bytes"]
        else:
            token_bytes = sum(f.stat().st_size for f in (tokens_dir(dataset, tokenizer) / split).glob("*.bin"))
            if token_bytes == 0:
                continue
            tokens = token_bytes // 2
            text_bytes = sum(f.stat().st_size for f in (root / 'text' / split).glob("*.txt"))
        stats[f"{split}_tokens"] = tokens
        stats[f"{split}_bytes_per_token"] = text_bytes / tokens if text_bytes else None
    return stats
