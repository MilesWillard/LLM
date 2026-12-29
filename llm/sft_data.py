"""Supervised fine-tuning (SFT) data: the chat template, the loss mask, the SFT dataset registry, and batches
of conversations padded to the context length.

The chat template, used for training here and for prompting in sample.py:

    <|endoftext|><|im_start|><|user|>Hi!<|im_end|><|im_start|><|assistant|>Hello! How can I help?<|im_end|>...

<|endoftext|> starts every conversation, as it starts every document in pretraining. Every token gets a
`learn` flag: 1 if the model is trained to predict it, 0 if not. Only the assistant's replies and the
<|im_end|> that closes each of them are learned, so the loss covers what the assistant says and when it stops.
The user's turns and the <|im_start|><|role|> headers are context only. In a batch the targets are the
inputs shifted by one, so the flag of the *target* token decides: unlearned targets and padding become
IGNORE, which cross_entropy skips (its ignore_index is -100 by default).

System turns are folded into the next user turn (there's no system token), and trailing user turns are cut.
Conversations with no assistant turn, an unknown role, or a special-token string inside a message are dropped when the dataset is built;
conversations longer than the run's context are dropped when it's loaded.

On disk, data/datasets/<name>/sft/<tokenizer>/<split>/:
  tokens.bin    uint16, every conversation's tokens back to back
  learn.bin     uint8, the learn flag of each token
  offsets.npy   int64, conversation i is tokens[offsets[i]:offsets[i+1]]
  info.json     counts, and the special-token ids the files were built with
"""
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from .paths import DATA_PATH

IGNORE = -100  # target value cross_entropy skips (its default ignore_index)

EOT, IM_START, IM_END = "<|endoftext|>", "<|im_start|>", "<|im_end|>"
ROLE_TOKENS = {"user": "<|user|>", "assistant": "<|assistant|>"}
SPECIAL = (EOT, IM_START, IM_END, *ROLE_TOKENS.values(), "<|think|>")


# ------------------------------------------------------------------------------------------- registry

def messages_column(row):
    """Rows that already hold a list of {"role", "content"} dicts in "messages" (smol-smoltalk)."""
    return row["messages"]


def sharegpt_without_system(row):
    """ShareGPT rows: "conversations" = [{"from": "system" / "human" / "gpt", "value"}]. The system turn is dropped:
    in the forum set it's only "A chat on 4chan board /vg/", and keeping it would tie the tone to a prompt that
    chats never start with."""
    roles = {"human": "user", "gpt": "assistant"}
    return [{"role": roles.get(t["from"], t["from"]), "content": t["value"]}
            for t in row["conversations"] if t["from"] != "system"]


@dataclass(frozen=True)
class SFTSpec:
    hf_name: str
    hf_config: Optional[str] = None
    splits: Dict[str, str] = field(default_factory=lambda: {"train": "train", "validation": "test"})
    holdout: Optional[float] = None  # for datasets with only a train split: this fraction becomes validation
    to_messages: Callable[[dict], List[dict]] = messages_column  # Hugging Face row -> [{"role", "content"}]

    def __post_init__(self):
        if self.holdout is not None:
            assert set(self.splits) == {"train"}, "holdout carves validation out of train: give splits={'train': ...}"


def gsm8k_worked_solution(row):
    """GSM8K: the question, and its worked solution as the reply. The calculator annotations ("<<48/2=24>>") are
    dropped and the closing "#### 72" becomes "The answer is 72.", so the reply reads as plain text and its last
    number is the answer (what llm/rl_data.py grades)."""
    work, _, answer = row["answer"].rpartition("####")
    work = re.sub(r"<<[^>]*>>", "", work).strip()
    return [{"role": "user", "content": row["question"]},
            {"role": "assistant", "content": f"{work}\nThe answer is {answer.strip()}."}]


SFT_DATASETS = {
    # ~460k short synthetic conversations, distilled for small models (SmolLM2's SFT mix, minus the long ones)
    "smol_smoltalk": SFTSpec("HuggingFaceTB/smol-smoltalk"),
    # 10k short 4chan threads (mostly one exchange), all with the top quality score from an LLM grader. Only a
    # train split, so 5% is held out. Small: keep its weight low enough that it isn't repeated more than a
    # few times (sft.py prints the epochs of each dataset).
    "forum_4chan": SFTSpec("redue/4chan-10k-shuffled", splits={"train": "train"}, holdout=0.05,
                           to_messages=sharegpt_without_system),
    # 7.5k grade-school math problems with worked, step-by-step solutions (1.3k in the test split)
    "gsm8k": SFTSpec("openai/gsm8k", "main", to_messages=gsm8k_worked_solution),
}


def get_spec(name):
    if name not in SFT_DATASETS:
        raise SystemExit(f"unknown SFT dataset {name!r}; add it to SFT_DATASETS in llm/sft_data.py "
                         f"(known: {sorted(SFT_DATASETS)})")
    return SFT_DATASETS[name]


def sft_dir(name, tokenizer):
    return DATA_PATH / name / "sft" / tokenizer


# ----------------------------------------------------------------------------------- chat template

class ChatTemplate:
    """Turns conversations into token ids and learn flags with one tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = {s: tokenizer.token_to_id(s) for s in SPECIAL}
        missing = [s for s, i in self.ids.items() if i is None]
        assert not missing, f"the tokenizer has no {missing}"
        self.eot, self.im_start, self.im_end = self.ids[EOT], self.ids[IM_START], self.ids[IM_END]

    @staticmethod
    def normalize(messages):
        """[{"role", "content"}] -> user/assistant turns only, system turns folded into the next user turn.
        None if the conversation can't be used."""
        turns, system = [], []
        for m in messages:
            role, content = m["role"], m["content"].strip()
            if any(s in content for s in SPECIAL):
                return None  # the tokenizer would read these as the real special tokens
            if role == "system":
                system.append(content)
                continue
            if role not in ROLE_TOKENS:
                return None
            if role == "user" and system:
                content = "\n\n".join(system + [content])
            system = []  # a system turn right before an assistant turn is dropped
            turns.append({"role": role, "content": content})
        while turns and turns[-1]["role"] != "assistant":
            turns.pop()  # trailing user turns have nothing to learn
        return turns or None

    def header(self, role):
        return [self.im_start, self.ids[ROLE_TOKENS[role]]]

    def encode(self, messages):
        """A conversation -> (ids, learn) as int lists of equal length, or None if it's dropped."""
        turns = self.normalize(messages)
        if turns is None:
            return None
        encs = self.tokenizer.encode_batch([t["content"] for t in turns])
        ids, learn = [self.eot], [0]
        for t, enc in zip(turns, encs):
            body = list(enc.ids) + [self.im_end]
            ids += self.header(t["role"]) + body
            learn += [0, 0] + [int(t["role"] == "assistant")] * len(body)
        return ids, learn

    def prompt(self, messages):
        """Token ids to generate the assistant's next reply from: the conversation so far (ending with a user
        turn) plus the assistant header. Generation should stop at <|im_end|>."""
        turns = self.normalize(messages + [{"role": "assistant", "content": ""}])
        assert turns is not None, "couldn't format the prompt"
        ids = [self.eot]
        for t in turns[:-1]:
            ids += self.header(t["role"]) + self.tokenizer.encode(t["content"]).ids + [self.im_end]
        return ids + self.header("assistant")


# --------------------------------------------------------------------------------------- on disk

class SplitWriter:
    """Appends encoded conversations to one split's files (see the module docstring)."""

    def __init__(self, folder, template):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.tokens = open(folder / "tokens.bin.tmp", "wb")
        self.learn = open(folder / "learn.bin.tmp", "wb")
        self.offsets = [0]
        self.learned = 0
        self.template = template

    def add(self, ids, learn):
        self.tokens.write(np.asarray(ids, dtype=np.uint16).tobytes())
        self.learn.write(np.asarray(learn, dtype=np.uint8).tobytes())
        self.offsets.append(self.offsets[-1] + len(ids))
        self.learned += sum(learn)

    def close(self, **info):
        """Renames the files into place only now, so an interrupted build leaves no half-written split."""
        self.tokens.close()
        self.learn.close()
        offsets = np.asarray(self.offsets, dtype=np.int64)
        np.save(self.folder / "offsets.npy", offsets)
        (self.folder / "tokens.bin.tmp").replace(self.folder / "tokens.bin")
        (self.folder / "learn.bin.tmp").replace(self.folder / "learn.bin")
        lengths = np.diff(offsets)
        info = {"conversations": len(lengths), "tokens": int(offsets[-1]), "learned_tokens": self.learned,
                "fit_1024": int((lengths <= 1025).sum()),
                "median_tokens": int(np.median(lengths)) if len(lengths) else 0,
                "special_ids": self.template.ids, **info}
        with open(self.folder / "info.json", "w") as f:
            json.dump(info, f, indent=2)
        return info


class SFTSplit:
    """One split of one SFT dataset, memory-mapped. Only conversations that fit in `context` are used:
    a conversation of n tokens gives n - 1 (input, target) pairs, so n <= context + 1."""

    def __init__(self, name, tokenizer, split, context):
        folder = sft_dir(name, tokenizer) / split
        if not (folder / "offsets.npy").is_file():
            raise SystemExit(f"no SFT data in {folder}: run scripts/data_prep/build_sft_dataset.py "
                             f"--dataset {name} --tokenizer {tokenizer}")
        self.name = name
        self.tokens = np.memmap(folder / "tokens.bin", dtype=np.uint16, mode="r")
        self.learn = np.memmap(folder / "learn.bin", dtype=np.uint8, mode="r")
        self.offsets = np.load(folder / "offsets.npy")
        with open(folder / "info.json") as f:
            self.info = json.load(f)
        self.pad_id = self.info["special_ids"][EOT]  # never a target, so any id works
        lengths = np.diff(self.offsets)
        self.rows = np.flatnonzero(lengths <= context + 1)  # the conversations we use
        self.too_long = len(lengths) - len(self.rows)
        self.context = context

    def __len__(self):
        return len(self.rows)

    def fill(self, i, x, m):
        """Write conversation i (of the ones that fit) into the numpy rows x (tokens) and m (learn flags)."""
        r = self.rows[i]
        s, e = self.offsets[r], self.offsets[r + 1]
        x[:e - s] = self.tokens[s:e]
        m[:e - s] = self.learn[s:e]

    def eval_set(self, n, device):
        """n conversations evenly spaced through the split (the same ones every eval), as one batch."""
        idx = np.unique(np.linspace(0, len(self) - 1, num=min(n, len(self)), dtype=np.int64))
        return make_batch([(self, int(i)) for i in idx], self.context, self.pad_id, device)


def make_batch(items, context, pad_id, device):
    """items: (split, i) pairs -> (inputs, targets), each (len(items), context), right-padded. Targets are
    the inputs shifted by one, with IGNORE wherever the target token isn't learned or is padding."""
    x = np.full((len(items), context + 1), pad_id, dtype=np.int64)
    m = np.zeros((len(items), context + 1), dtype=bool)
    for b, (split, i) in enumerate(items):
        split.fill(i, x[b], m[b])
    x, m = torch.from_numpy(x), torch.from_numpy(m)
    targets = torch.where(m[:, 1:], x[:, 1:], IGNORE)
    return x[:, :-1].to(device), targets.to(device)


class MixtureSampler:
    """Training batches from a mixture of SFT splits. Each row picks its dataset by weight, then takes that
    dataset's next conversation in a shuffled order, which is reshuffled after every full pass. Uses its own
    generator, so the data order depends only on the seed."""

    def __init__(self, splits: List[SFTSplit], weights: List[float], seed):
        self.splits = splits
        self.weights = torch.tensor(weights)
        self.gen = torch.Generator().manual_seed(seed)
        self.order = [torch.randperm(len(s), generator=self.gen) for s in splits]
        self.cursor = [0] * len(splits)
        self.context, self.pad_id = splits[0].context, splits[0].pad_id

    def state_dict(self):
        """Where the sampler is in the data, for a checkpoint: only tensors, lists and ints."""
        return {"gen": self.gen.get_state(), "order": self.order, "cursor": list(self.cursor)}

    def load_state_dict(self, state):
        """Continue from a state_dict(): the next batches are the ones the saved sampler would have made."""
        sizes = [len(o) for o in state["order"]]
        assert sizes == [len(s) for s in self.splits], \
            f"the SFT data changed since the checkpoint: {sizes} conversations then, {[len(s) for s in self.splits]} now"
        self.gen.set_state(state["gen"].cpu())  # load_checkpoint may have put these on the GPU
        self.order = [o.cpu() for o in state["order"]]
        self.cursor = list(state["cursor"])

    def next_item(self, d):
        if self.cursor[d] == len(self.order[d]):
            self.order[d] = torch.randperm(len(self.splits[d]), generator=self.gen)
            self.cursor[d] = 0
        i = int(self.order[d][self.cursor[d]])
        self.cursor[d] += 1
        return self.splits[d], i

    def batch(self, batch_size, device):
        which = torch.multinomial(self.weights, batch_size, replacement=True, generator=self.gen)
        return make_batch([self.next_item(d) for d in which.tolist()], self.context, self.pad_id, device)
