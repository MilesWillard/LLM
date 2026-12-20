"""Hugging Face chat dataset -> SFT token files (tokens, learn flags, offsets), with the chat template in
llm/sft_data.py.

  python build_sft_dataset.py --dataset smol_smoltalk --tokenizer gpt2

Writes data/datasets/<dataset>/sft/<tokenizer>/<split>/ and prints what it kept. Rebuilding overwrites it.
SFT datasets are small (smol-smoltalk is ~0.5 GB of text), so this runs on the Mac in a few minutes.
"""
import argparse
import json
from collections import Counter

from datasets import load_dataset
from tokenizers import Tokenizer

from llm.datasets import holdout_split
from llm.paths import tokenizer_path
from llm.sft_data import ChatTemplate, SplitWriter, get_spec, sft_dir

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", required=True, help="a name from SFT_DATASETS in llm/sft_data.py")
p.add_argument("--tokenizer", default="gpt2", help="data/tokenizers/<name>.json")
args = p.parse_args()

spec = get_spec(args.dataset)
template = ChatTemplate(Tokenizer.from_file(str(tokenizer_path(args.tokenizer))).compile())
root = sft_dir(args.dataset, args.tokenizer)
our_splits = ["train", "validation"] if spec.holdout else list(spec.splits)
writers = {s: SplitWriter(root / s, template) for s in our_splits}
dropped = Counter()

for our_split, hf_split in spec.splits.items():
    for row in load_dataset(spec.hf_name, spec.hf_config, split=hf_split, streaming=True):
        messages = spec.to_messages(row)
        split = our_split
        if spec.holdout:
            # by a hash of the conversation, so a rebuild puts every conversation in the same split
            split = holdout_split(json.dumps(messages, sort_keys=True), {"validation": spec.holdout})
        encoded = template.encode(messages)
        if encoded is None:
            dropped[split] += 1
            continue
        writers[split].add(*encoded)

for split, w in writers.items():
    info = w.close(dataset=args.dataset, hf_name=spec.hf_name, tokenizer=args.tokenizer, dropped=dropped[split])
    print(f"{split}: {info['conversations']:,} conversations ({info['dropped']:,} dropped), "
          f"{info['tokens']:,} tokens, {info['learned_tokens']:,} learned; median {info['median_tokens']} tokens, "
          f"{info['fit_1024'] / max(info['conversations'], 1):.1%} fit in 1024")
