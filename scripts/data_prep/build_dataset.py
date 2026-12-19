"""Hugging Face dataset -> token shards, without writing the text to disk.

  python build_dataset.py --dataset fineweb_edu --tokenizer gpt2 --max-files 2
  python build_dataset.py --dataset pg19 --tokenizer gpt2

Works one source file (a parquet file on the Hub) at a time. Each finished file leaves a record in
data/datasets/<ds>/tokens/<tokenizer>/done/, so rerunning skips what's built and --max-files N can be
raised later to add more data. Validation/test documents are held out as llm/datasets.py says (by a hash
of the document id), so adding files never moves a document between splits.

The same build runs on Modal, one container per source file: cloud/modal_data.py --step build.
At ~1 GB of text per FineWeb-Edu source file, the Mac is fine for a few files; use Modal for 10B+ tokens.
"""
import argparse

from tokenizers import Tokenizer

from llm.datasets import get_spec, open_stream, num_files, sources, iter_rows, split_of
from llm.paths import DATA_PATH, tokenizer_path
from llm.shards import (sha256, tokenize_rows, is_done, check_tokenizer, check_no_legacy_shards,
                        source_name, upgrade_names)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", required=True, help="a name from DATASETS in llm/datasets.py")
p.add_argument("--tokenizer", default="gpt2", help="data/tokenizers/<name>.json")
p.add_argument("--max-files", type=int, default=None, help="only the first N source files of each split")
args = p.parse_args()

spec = get_spec(args.dataset)
tokenizer = Tokenizer.from_file(str(tokenizer_path(args.tokenizer))).compile()
tok_hash = sha256(tokenizer_path(args.tokenizer))
tokens_root = DATA_PATH / args.dataset / 'tokens' / args.tokenizer
check_no_legacy_shards(tokens_root)
upgrade_names(tokens_root)
check_tokenizer(tokens_root, tok_hash)

for hf_split, our_split in sources(spec):
    stream = open_stream(spec, hf_split)
    n = num_files(stream)
    first = min(n, args.max_files) if args.max_files else n
    todo = [i for i in range(first) if not is_done(tokens_root, source_name(hf_split, f"f{i:05d}"))]
    print(f"{args.dataset} {hf_split}: {n} source files; building {len(todo)} (of the first {first})", flush=True)
    for i in todo:
        source = source_name(hf_split, f"f{i:05d}")  # e.g. train-f00012
        counts = tokenize_rows(iter_rows(spec, hf_split, i, stream=stream),
                               lambda row: split_of(row, spec, our_split), spec.text_field,
                               tokenizer, tokens_root, args.dataset, source, tok_hash)
        print(f"{source}: " + ", ".join(f"{s} {c['tokens']:,} tokens" for s, c in sorted(counts.items())), flush=True)
