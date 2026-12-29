"""Configs shared by every script: model sizes, the pretraining config, and the device/dtype settings."""
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class ModelConfig:
    vocab: int = 50_000
    dim: int = 768
    layers: int = 12
    heads: int = 12
    # Grouped-query attention: K/V heads, each shared by heads // n_kv_heads query heads.
    # None means n_kv_heads = heads (plain multi-head attention), which is also what checkpoints
    # saved before this option existed get. 1 is multi-query attention.
    n_kv_heads: Optional[int] = None
    head_size: int = field(init=False)
    hidden: int = 3072
    dropout: float = 0.0
    # RoPE base: pair i of a head rotates by pos * rope_theta^(-2i/head_size). Checkpoints saved before
    # this field existed used 10000, the default.
    rope_theta: float = 10000.0
    # YaRN context extension (model.Rotary): rope_context is the context the model was pretrained on,
    # rope_scale how many times longer it should now handle (1 = plain RoPE). The model's max context
    # defaults to rope_context * rope_scale. Checkpoints saved before these fields get 1024 and 1.
    rope_context: int = 1024
    rope_scale: float = 1.0

    def __post_init__(self):
        assert self.dim % self.heads == 0
        if self.n_kv_heads is None:
            self.n_kv_heads = self.heads
        assert self.heads % self.n_kv_heads == 0, "heads must be a multiple of n_kv_heads"
        self.head_size = self.dim // self.heads


# Named model sizes. Pick one with `pretrain.py new --preset NAME`.
PRESETS = {
    "gpt2_small": ModelConfig(),  # 12L / 768d / 12h, FFN 4x
    "shakespeare_tiny": ModelConfig(vocab=2_000, dim=128, layers=4, heads=4, hidden=512),  # the 1.3M Shakespeare model
    'ReGLU': ModelConfig(hidden=2048),
    'GQA': ModelConfig(hidden=2048,n_kv_heads=4)
}


def gqa_family(dim):
    """The size family for the hyperparameter / scaling-law sweep: the GQA preset's shape scaled in width
    and depth together. Head size 64, layers = heads = dim/64, 3 query heads per K/V head, gated FFN 8/3*dim.
    gqa_d768 is exactly the GQA preset. dim must be a multiple of 192."""
    assert dim % 192 == 0, "dim must be a multiple of 192 (heads divisible by 3, FFN 8/3*dim whole)"
    heads = dim // 64
    return ModelConfig(dim=dim, layers=heads, heads=heads, n_kv_heads=heads // 3, hidden=8 * dim // 3)


PRESETS.update({f"gqa_d{d}": gqa_family(d) for d in (384, 576, 768, 960, 1152, 1344)})


@dataclass
class TrainConfig:
    dataset: str = 'pg19'         # folder in data/datasets, or a mixture "fineweb_edu:0.8,pg19:0.2" (see parse_mixture)
    tokenizer: str = 'gpt2'
    context: int = 1024
    batch_size: int = 10          # sequences per micro-batch
    accumulation_steps: int = 10  # micro-batches per optimizer step
    steps: int = 15_000           # optimizer steps

    max_lr: float = 1e-3
    schedule: str = 'wsd'         # 'wsd' or 'cosine'
    warmup_frac: float = .05
    decay_frac: float = .1        # WSD only: final fraction of steps spent decaying to 0
    weight_decay: float = .01     # AdamW: embedding and output matrices (norm gains and biases get none)
    muon_weight_decay: float = .1 # Muon: the hidden weight matrices (decoupled, scaled by the lr like AdamW's)
    adamw_lr_ratio: float = 1.0   # AdamW's lr (embedding, output, gains, biases) = adamw_lr_ratio * Muon's lr
    grad_clip: float = 1.0

    eval_interval: int = 200      # evaluate every N optimizer steps (plus the first and final step)
    ckpt_interval: int = 1000     # overwrite ckpt/latest.pt every N optimizer steps; must be a multiple of eval_interval
    train_eval_seqs: int = 50     # evenly spaced training windows, evaluated in eval mode, for a noise-free train curve
    val_eval_seqs: int = 200      # evenly spaced validation windows

    keep_ckpts: str = ''          # steps at which to also save ckpt/step_<k>.pt, e.g. "8000,16000": branch points
                                  # for WSD decays started before the end (see cloud/modal_sweep.py)

    seed: int = 70

    def __post_init__(self):
        assert self.schedule in ('wsd', 'cosine'), f"unknown schedule {self.schedule!r}"
        assert self.ckpt_interval % self.eval_interval == 0, "ckpt_interval must be a multiple of eval_interval"
        parse_mixture(self.dataset)  # fail early on a malformed mixture
        self.keep_steps  # fail early on a malformed keep_ckpts

    @property
    def keep_steps(self):
        """keep_ckpts as a set of steps."""
        return {int(s) for s in self.keep_ckpts.split(",") if s.strip()}

    @property
    def mixture(self):
        """{dataset: weight}, weights summing to 1."""
        return parse_mixture(self.dataset)


@dataclass
class SFTConfig:
    """Supervised fine-tuning (scripts/sft.py). Each batch row is one conversation, right-padded to `context`.
    The optimizer fields mean the same as in TrainConfig, so train_utils.build_optimizer takes either."""
    data: str = 'smol_smoltalk'   # SFT dataset in llm/sft_data.py, or a mixture "smol_smoltalk:0.85,forum:0.15"
    context: int = 1024
    batch_size: int = 10          # conversations per micro-batch
    accumulation_steps: int = 10  # micro-batches per optimizer step
    epochs: float = 2.0           # passes over the mixture's first dataset; the others follow from their weights

    max_lr: float = 1.5e-4        # ~10x below big_d1344's pretraining 1.5e-3
    warmup_frac: float = .03      # then cosine decay to 0
    weight_decay: float = .01
    muon_weight_decay: float = .1
    adamw_lr_ratio: float = 1.0
    grad_clip: float = 1.0

    eval_interval: int = 200      # optimizer steps
    ckpt_interval: int = 400      # overwrite ckpt/latest.pt every N optimizer steps; must be a multiple of eval_interval
    val_rows: int = 500           # validation conversations per dataset, evenly spaced through its split

    seed: int = 70

    def __post_init__(self):
        assert self.ckpt_interval % self.eval_interval == 0, "ckpt_interval must be a multiple of eval_interval"
        parse_mixture(self.data)

    @property
    def mixture(self):
        return parse_mixture(self.data)


@dataclass
class DAPOConfig:
    """DAPO reinforcement learning (scripts/dapo.py). A step samples `group_size` replies to each of many
    problems, keeps `prompts_per_step` groups whose replies weren't all right or all wrong (dynamic sampling),
    and makes `updates_per_step` optimizer steps on them. The optimizer fields mean the same as in SFTConfig."""
    data: str = 'gsm8k'           # RL dataset in llm/rl_data.py
    group_size: int = 16          # replies per problem (G); advantages are rewards normalized within the group
    prompts_per_step: int = 32    # kept groups per step: 512 replies at G = 16
    rollout_batch: int = 512      # replies decoded at once; a finished reply's row goes to the next one
    max_sample_factor: float = 4.0  # dynamic sampling gives up after this many * prompts_per_step groups
    updates_per_step: int = 4     # optimizer steps per batch of rollouts (mini-batches of 128 replies)
    micro_batch: int = 8          # replies per forward/backward
    steps: int = 150              # rollout steps

    max_new_tokens: int = 512     # longest reply (L_max)
    overlong_buffer: int = 128    # replies longer than max_new_tokens - this get a penalty growing linearly to -1
    temperature: float = 1.0
    clip_low: float = 0.2         # ratio clipped to [1 - clip_low, 1 + clip_high]: clip-higher
    clip_high: float = 0.28

    max_lr: float = 2e-6          # constant after warmup
    warmup_steps: int = 5         # rollout steps
    weight_decay: float = 0.0
    muon_weight_decay: float = 0.0
    adamw_lr_ratio: float = 1.0
    grad_clip: float = 1.0

    eval_interval: int = 10       # rollout steps
    eval_prompts: int = 256       # fixed test problems, group_size samples each
    seed: int = 70

    def __post_init__(self):
        assert self.prompts_per_step * self.group_size % (self.updates_per_step * self.micro_batch) == 0, \
            "replies per step must split evenly into updates_per_step mini-batches of whole micro-batches"
        assert 0 < self.overlong_buffer < self.max_new_tokens


def parse_mixture(spec):
    """"pg19" -> {"pg19": 1.0};  "fineweb_edu:0.8,pg19:0.2" -> {"fineweb_edu": 0.8, "pg19": 0.2}.
    Weights are relative (normalized to sum to 1), so "fineweb_edu:4,pg19:1" is the same mix."""
    mix = {}
    for part in spec.split(","):
        name, _, w = part.strip().partition(":")
        assert name and name not in mix, f"bad dataset mixture {spec!r}"
        mix[name] = float(w) if w else 1.0
        assert mix[name] > 0, f"weights must be positive: {spec!r}"
    total = sum(mix.values())
    return {k: v / total for k, v in mix.items()}


# ---- device and dtype (the same for training, profiling and sampling) ----
dt = torch.float32

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

use_bf16 = (device.type == "cuda")
