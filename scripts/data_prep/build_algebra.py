"""Synthetic worked algebra (llm/algebra.py) -> token shards in data/datasets/algebra/tokens/<tokenizer>/.

  python build_algebra.py                          # 220M train tokens, 1M each for validation and test
  python build_algebra.py --train-tokens 20000000  # a smaller build

Takes a few minutes on a laptop. The same build runs on Modal: cloud/modal_data.py --step algebra.
Rebuilding replaces the old shards (the problems come from fixed seeds, so the result is the same).
"""
import argparse

from tokenizers import Tokenizer

from llm.algebra import build
from llm.paths import DATA_PATH, tokenizer_path
from llm.shards import sha256

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--tokenizer", default="gpt2", help="data/tokenizers/<name>.json")
p.add_argument("--train-tokens", type=int, default=220_000_000)
p.add_argument("--eval-tokens", type=int, default=1_000_000, help="for each of validation and test")
args = p.parse_args()

tokenizer = Tokenizer.from_file(str(tokenizer_path(args.tokenizer))).compile()
build(DATA_PATH / "algebra" / "tokens" / args.tokenizer, tokenizer, sha256(tokenizer_path(args.tokenizer)),
      train_tokens=args.train_tokens, eval_tokens=args.eval_tokens, log=lambda m: print(m, flush=True))
