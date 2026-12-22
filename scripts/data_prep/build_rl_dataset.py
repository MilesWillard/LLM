"""Hugging Face math dataset -> RL problems (question + numeric answer) for scripts/dapo.py.

  python build_rl_dataset.py --dataset gsm8k
  python build_rl_dataset.py --dataset math_story

Writes data/datasets/<dataset>/rl/<split>.jsonl (train and test, and validation where the source has one), one
problem per line: {"question", "answer"}, or for math_story the four versions of the problem and the answer. The
text stays text: dapo.py tokenizes the prompts when it loads them (they're small). The generated arith1..arith5 datasets in
llm/rl_data.py need no build.
"""
import argparse
import json

from datasets import load_dataset

from llm.rl_data import last_number, rl_dir


def gsm8k(row):
    """GSM8K solutions end with "#### <answer>"."""
    answer = last_number(row["answer"].rsplit("####", 1)[1])
    return {"question": row["question"].strip(), "answer": answer} if answer is not None else None


def math_story(row):
    """One sum written four ways: the equation and three stories of rising complexity. All four are kept;
    llm/rl_data.py picks one per dataset name (math_eq, math_story1..3)."""
    return {"eq": row["eq_qs"].strip(), **{f"story_{k}": row[f"story_{k}_qs"].strip() for k in (1, 2, 3)},
            "answer": row["answer"]}


# name: (Hugging Face name, config, {our split: theirs}, row -> JSON record or None to skip)
BUILDERS = {
    "gsm8k": ("openai/gsm8k", "main", {"train": "train", "test": "test"}, gsm8k),
    "math_story": ("azminetoushikwasi/math-story-problems", None,
                   {"train": "train", "validation": "validation", "test": "test"}, math_story),
}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", required=True, choices=sorted(BUILDERS))
args = p.parse_args()

hf_name, hf_config, splits, record_of = BUILDERS[args.dataset]
out = rl_dir(args.dataset)
out.mkdir(parents=True, exist_ok=True)
for ours, theirs in splits.items():
    rows = load_dataset(hf_name, hf_config, split=theirs)
    kept = 0
    with open(out / f"{ours}.jsonl", "w") as f:
        for row in rows:
            record = record_of(row)
            if record is not None:
                f.write(json.dumps(record) + "\n")
                kept += 1
    print(f"{args.dataset} {ours}: {kept:,} of {len(rows):,} rows -> {out / f'{ours}.jsonl'}", flush=True)
