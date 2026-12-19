"""Text shards in data/datasets/<ds>/text/<split>/ -> token shards in data/datasets/<ds>/tokens/<tokenizer>/<split>/.

  python tokenize_dataset.py --dataset shakespeare --tokenizer gpt2

For datasets whose text you have on disk (Shakespeare, or text from text_download.py). Each text file is
split into documents at "<|endoftext|>", and the end-of-text id is appended after every document.
Text files that were already tokenized (they have a record in tokens/<tokenizer>/done/) are skipped,
so an interrupted run picks up where it stopped. For FineWeb-Edu use build_dataset.py instead.
"""
import argparse

from tokenizers import Tokenizer

from llm.paths import DATA_PATH, tokenizer_path
from llm.shards import (EOT, sha256, tokenize_rows, is_done, check_tokenizer, check_no_legacy_shards,
                        source_name, upgrade_names)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", required=True)
p.add_argument("--tokenizer", default="gpt2", help="data/tokenizers/<name>.json")
args = p.parse_args()

tokenizer = Tokenizer.from_file(str(tokenizer_path(args.tokenizer))).compile()
tok_hash = sha256(tokenizer_path(args.tokenizer))
tokens_root = DATA_PATH / args.dataset / 'tokens' / args.tokenizer
check_no_legacy_shards(tokens_root)
upgrade_names(tokens_root)
check_tokenizer(tokens_root, tok_hash)

text_root = DATA_PATH / args.dataset / 'text'
for split_dir in sorted(d for d in text_root.iterdir() if d.is_dir()):
    split = split_dir.name
    for txt_path in sorted(split_dir.glob(f"{args.dataset}_{split}_*.txt")):
        source = source_name(split, f"text{txt_path.stem.rsplit('_', 1)[-1]}")  # e.g. train-text0003
        if is_done(tokens_root, source):
            continue
        docs = [d.strip() for d in txt_path.read_text(encoding="utf-8").split(EOT)]
        rows = ({"text": d} for d in docs if d)
        counts = tokenize_rows(rows, lambda row: split, "text", tokenizer, tokens_root, args.dataset, source, tok_hash)
        print(f"Saved {txt_path.stem} -> {counts[split]['tokens']:,} tokens ({counts[split]['docs']} docs)", flush=True)
