"""RL data (scripts/dapo.py): problems with a checkable numeric answer, their chat prompts, and the reward.

A problem is a question and its answer, a number. The prompt is the question as a single user turn in the chat
template (llm/sft_data.py), with nothing added: the SFT model already answers in its own words. The reply is
graded by its LAST number (commas dropped, so "1,200" is 1200): correct if it equals the answer. That's lenient
on purpose. The model gets credit without first having to learn a strict answer format, and RL then pushes it
toward ending with the answer.

Datasets:
  gsm8k          grade-school math word problems, 2-8 steps (7,473 train / 1,319 test). Built once with
                 scripts/data_prep/build_rl_dataset.py into data/datasets/gsm8k/rl/{train,test}.jsonl.
  math_eq        azminetoushikwasi/math-story-problems: a ± b ± c with a 4-digit first number and mostly 3-4
  math_story1..3 digit others (131k train / 1k validation / 3k test), written as the bare equation (math_eq) or
                 as a story: 1 one kind of object, 2 related objects, 3 several categories and places with
                 distractors. Built once with build_rl_dataset.py --dataset math_story; the four names share it.
  arith1..arith5 generated problems of rising difficulty, made on the fly from a seed (nothing on disk):
                 1 a + b, 2 a × b or a − b, 3 three numbers and two operations, 4 one-step word problems,
                 5 two-step word problems. Train and test use different seeds.
"""
import json
import random
import re

from .paths import DATA_PATH

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_number(text):
    """The last number in `text` as a float, or None."""
    found = NUMBER.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:  # e.g. "1,2,3" → "123" is fine, but a stray "-," isn't a number
        return None


def is_correct(reply, answer):
    got = last_number(reply)
    return got is not None and abs(got - answer) < 1e-6


# ------------------------------------------------------------------------------------- generated

NAMES = ["Mia", "Sam", "Ava", "Leo", "Zoe", "Max", "Ivy", "Ben", "Ella", "Noah", "Lily", "Owen"]
ITEMS = ["apples", "pencils", "stickers", "marbles", "books", "cookies", "cards", "shells", "coins", "stamps"]


def arith_problem(level, rng):
    """One generated problem: (question, answer)."""
    if level == 1:
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        return f"What is {a} + {b}?", a + b
    if level == 2:
        if rng.random() < 0.5:
            a, b = rng.randint(2, 12), rng.randint(2, 99)
            return f"What is {a} × {b}?", a * b
        b = rng.randint(1, 99)
        a = rng.randint(b + 1, b + 150)
        return f"What is {a} - {b}?", a - b
    if level == 3:
        a, b, c = rng.randint(2, 20), rng.randint(2, 20), rng.randint(1, 50)
        form = rng.randrange(3)
        if form == 0:
            return f"What is {a} × {b} + {c}?", a * b + c
        if form == 1:
            return f"What is {a} × {b} - {c}?", a * b - c
        return f"What is {c} + {a} × {b}?", c + a * b
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    if level == 4:
        a, b = rng.randint(3, 40), rng.randint(2, 30)
        form = rng.randrange(3)
        if form == 0:
            return f"{name} has {a} {item} and gets {b} more. How many {item} does {name} have now?", a + b
        if form == 1:
            a += b
            return f"{name} has {a} {item} and gives away {b}. How many {item} does {name} have left?", a - b
        return (f"{name} buys {a} bags of {item}. Each bag has {b} {item}. How many {item} does {name} buy?",
                a * b)
    if level == 5:
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        c = rng.randint(2, a * b - 1)
        form = rng.randrange(2)
        if form == 0:
            return (f"{name} buys {a} boxes of {item} with {b} {item} in each box, then gives away {c} {item}. "
                    f"How many {item} does {name} have left?"), a * b - c
        return (f"{name} has {c} {item}. Then {name} buys {a} packs of {item} with {b} {item} in each pack. "
                f"How many {item} does {name} have now?"), c + a * b
    raise ValueError(f"no arithmetic level {level}")


# ------------------------------------------------------------------------------------------ splits

MATH_STORY = {"math_eq": "eq", **{f"math_story{k}": f"story_{k}" for k in (1, 2, 3)}}  # name -> field
RL_DATASETS = ["gsm8k", *MATH_STORY] + [f"arith{k}" for k in range(1, 6)]
GENERATED_SIZE = {"train": 50_000, "test": 1_000}


def rl_dir(name):
    return DATA_PATH / name / "rl"


def load_problems(name, split):
    """[(question, answer)] for a dataset's split ("train" or "test")."""
    if name.startswith("arith"):
        rng = random.Random(f"{name}-{split}")  # string seeds are stable across runs
        return [arith_problem(int(name[5:]), rng) for _ in range(GENERATED_SIZE[split])]
    if name not in RL_DATASETS:
        raise SystemExit(f"unknown RL dataset {name!r} (known: {RL_DATASETS})")
    source, field = ("math_story", MATH_STORY[name]) if name in MATH_STORY else (name, "question")
    path = rl_dir(source) / f"{split}.jsonl"
    if not path.is_file():
        raise SystemExit(f"no {path}: run scripts/data_prep/build_rl_dataset.py --dataset {source}")
    with open(path) as f:
        return [(r[field], float(r["answer"])) for r in map(json.loads, f)]


class RLSplit:
    """A dataset split's problems with their prompt token ids. Prompts longer than `max_prompt` tokens are
    dropped (the reply needs room in the context)."""

    def __init__(self, name, split, template, max_prompt):
        problems = load_problems(name, split)
        prompts = [template.prompt([{"role": "user", "content": q}]) for q, _ in problems]
        keep = [i for i, p in enumerate(prompts) if len(p) <= max_prompt]
        self.name = name
        self.questions = [problems[i][0] for i in keep]
        self.answers = [problems[i][1] for i in keep]
        self.prompts = [prompts[i] for i in keep]
        self.dropped = len(problems) - len(keep)

    def __len__(self):
        return len(self.prompts)


class ProblemSampler:
    """Problem indices in a shuffled order that's redrawn after each pass over the split."""

    def __init__(self, split: RLSplit, seed):
        self.n = len(split)
        self.rng = random.Random(seed)
        self.order = []

    def next(self, k):
        while len(self.order) < k:
            self.order += self.rng.sample(range(self.n), self.n)
        out, self.order = self.order[:k], self.order[k:]
        return out
