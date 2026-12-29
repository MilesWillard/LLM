# A transformer language model built from first principles

A decoder-only transformer written in PyTorch, growing step by step from a basic transformer toward a modern LLM. The core operations (RMSNorm, the activation, the embedding lookup) have hand-derived backward passes, and attention is a hand-written Triton FlashAttention kernel (forward and backward).

## What's implemented

| Component | Implementation |
|---|---|
| Architecture | Decoder-only transformer, pre-norm residual blocks |
| Attention | Causal self-attention with **grouped-query attention** (GQA: each K/V head shared by a group of query heads) and a **Triton FlashAttention kernel** (`llm/flash_attention.py`) that handles the K/V head groups itself, without copying K/V |
| Normalization | RMSNorm with a **hand-written backward pass** |
| Embedding | Lookup with a **hand-written backward pass** (scatter-add of gradients) |
| Feed-forward | Gated (ReGLU-style): softplus gate × linear projection, then down projection |
| Activation | Softplus ("smooth ReLU") with a **hand-written backward pass** |
| Positional encoding | Rotary (RoPE) on Q and K: a `Rotary` module holds half-width fp32 cos/sin tables (θ = `ModelConfig.rope_theta`), and the rotation runs in fp32 and rounds once. **YaRN** context extension (`rope_scale`, `rope_context`): per-frequency interpolation and the attention temperature |
| Initialization | GPT-2 style, with scaled residual projections |
| Tokenizer | Byte-level BPE (Hugging Face `tokenizers`); the current one is GPT-2's plus chat special tokens |
| Training | Muon (compiled, on the hidden matrices) + AdamW (embeddings, output, gains), warmup + WSD or cosine schedule, bf16 autocast, `torch.compile`, gradient accumulation, resumable checkpoints, branching from the pre-decay checkpoint or any kept step, `extend`: long-context training with YaRN from a checkpoint's weights |
| Fine-tuning | SFT on chat data: chat template with `<|im_start|>`/`<|im_end|>`/role tokens, loss on the assistant's replies only, one conversation per row right-padded to 1024, dataset mixtures, never-trained chat-token rows reset before training. RL with checkable answers (**DAPO**: GSM8K and generated arithmetic): group-normalized advantages, clip-higher, token-level loss, dynamic sampling, overlong shaping, no KL or reference model; rollouts from a bf16 copy of the policy with one KV-cache position per row |
| Inference | KV cache (bf16, stores the un-expanded GQA heads), decode step under `torch.compile` (`reduce-overhead`, eager prefill), temperature and top-p sampling; speculative decoding with a small draft model; a multi-turn **chat app in the browser** that keeps the KV cache across turns (each new turn is appended in one eager pass, decode stays compiled) |
| Cloud | Data building, training, profiling and sampling on Modal GPUs |

## Results so far

| Model | Data | Validation loss (nats/token) |
|---|---|---|
| 1.3M, 4 layers (first version) | Shakespeare, 1.8M tokens | 3.70 |
| 162M `gpt2_small` | PG-19, 3.07B tokens | 3.097 |
| 153M GQA + Muon (`muon_v2`) | PG-19 (GPT-2 tokenizer), 1.54B tokens | 2.896 |
| 540M `gqa_d1344` (`big_d1344`) | FineWeb-Edu 90% + PG-19 10%, 13.6B tokens | **2.702** |
| 540M `sft_v1` (SFT of `big_d1344`) | smol-smoltalk + forum chat, loss on assistant replies only | 1.205 |

Losses on different datasets and tokenizers aren't comparable. Run details are in the project notes.

## Layout

```
llm/                     the library: imported, never run directly
  paths.py               every project folder, defined once
  config.py              ModelConfig + PRESETS, TrainConfig, SFTConfig, DAPOConfig, device/dtype
  model.py               the transformer and its custom autograd Functions
  flash_attention.py     Triton FlashAttention, and flash_attention_cached: several new tokens against the KV cache
  flash_decode.py        Triton FlashDecoding: up to 8 new tokens against the KV cache (decoding, speculative verify, RL rollouts with one position per row)
  datasets.py            the dataset registry: Hugging Face source, splits, held-out val/test
  shards.py              writing token shards + done/ records of what's been built
  data.py                token shards -> batches (one dataset or a mixture), evaluation windows, dataset stats
  sft_data.py            SFT: chat template, loss masks, SFT dataset registry, padded conversation batches
  algebra.py             synthetic worked algebra (problems with step-by-step solutions) for pretraining, and its few-shot eval
  rl_data.py             RL: problems with a numeric answer (GSM8K, math_story, generated arith1..5), prompts, the reward
  train_utils.py         checkpoints, LR schedules, evaluation, CSV logs, plots
scripts/                 things you run
  pretrain.py            new / resume / branch a pretraining run
  sft.py                 supervised fine-tuning of a pretrained export on chat data
  dapo.py                DAPO reinforcement learning of an SFT model on checkable problems (--baseline: pass rates only)
  sample.py              generate text from a checkpoint (chat template + stop at <|im_end|> for SFT models)
  chat.py, chat.html     multi-turn chat with an SFT model in the browser, one KV cache per conversation
  profile_pretrain.py    speed and memory profile of real training steps
  profile_decode.py      speed and memory profile of the decode step alone (no prefill or compile; CUDA)
  analyze_sweep.py       plots and scaling-law fits for the sweep results in sweeps/
  data_prep/
    text_download.py     Hugging Face dataset -> data/datasets/<ds>/text/   (small datasets, reading)
    tokenizer_download.py  save a tokenizer to data/tokenizers/<name>.json
    tokenize_dataset.py  text/ -> data/datasets/<ds>/tokens/<tokenizer>/
    build_dataset.py     Hugging Face -> tokens directly, no text (FineWeb-Edu)
    build_sft_dataset.py Hugging Face chat dataset -> data/datasets/<ds>/sft/<tokenizer>/ (tokens, learn flags)
    build_rl_dataset.py  Hugging Face math dataset -> data/datasets/<ds>/rl/<split>.jsonl (question, answer)
    build_algebra.py     llm/algebra.py -> data/datasets/algebra/tokens/<tokenizer>/
cloud/                   (not kept in git) the same jobs on Modal (modal_data, modal_train, modal_profile, modal_sample),
                         plus modal_sweep: hyperparameter / scaling-law sweeps of many runs in parallel,
                         modal_decode_bench: sampling speed and correctness,
                         modal_profile_decode: profile_decode.py on Modal,
                         modal_sft: SFT data builds and fine-tuning runs,
                         modal_dapo: RL problem builds, baseline pass rates and DAPO runs, and
                         modal_pipeline: the math anneal + 32k YaRN extension end to end (data, both runs, a 32k kernel check, evals)
scratch/                 experiments, not kept in git
data/
  tokenizers/<name>.json
  datasets/<ds>/text/<split>/*.txt
  datasets/<ds>/tokens/<tokenizer>/<split>/*.bin   (uint16; splits: train, validation, sometimes test)
  datasets/<ds>/tokens/<tokenizer>/done/*.json     what each source file produced (tokens, text bytes)
  datasets/<ds>/sft/<tokenizer>/<split>/            SFT conversations: tokens.bin, learn.bin, offsets.npy, info.json
runs/<name>/             config.json, logs, ckpt/, final.pt, loss.png
profiles/                profiler output
sweeps/                  sweep results: <phase>.csv (one row per run) and <phase>_evals.csv (loss curves)
```

## Data

Datasets are listed once, in `llm/datasets.py`. FineWeb-Edu (`sample-100BT`) only has a train split, so
0.05% of its documents each are held out as validation and test, chosen by a hash of the document id.
Big datasets are tokenized straight from Hugging Face, one source file at a time (in parallel on Modal),
without keeping the text. A run can train on several datasets at once (`--dataset a:0.8,b:0.2`, all made
with the same tokenizer): each batch row picks its dataset by weight, and `eval.csv` gets a val loss per
dataset next to the weighted average. `finemath` (Hugging Face's FineMath-4plus, held-out val/test like FineWeb-Edu) and `algebra` (generated by `llm/algebra.py`, not downloaded) are the math datasets.

## Running it

```bash
uv sync                            # needs Python 3.11–3.13 (torch doesn't support 3.14 yet); creates .venv, installs everything in uv.lock, and `llm` in editable mode

uv run scripts/data_prep/tokenizer_download.py
uv run scripts/data_prep/build_dataset.py --dataset pg19 --tokenizer gpt2
uv run scripts/data_prep/build_dataset.py --dataset fineweb_edu --tokenizer gpt2 --max-files 1
uv run scripts/data_prep/tokenize_dataset.py --dataset shakespeare --tokenizer gpt2   # text already on disk
uv run scripts/data_prep/build_algebra.py

uv run scripts/pretrain.py new --run-name my_run --dataset pg19 --tokenizer gpt2
uv run scripts/pretrain.py new --run-name my_mix --dataset fineweb_edu:0.8,pg19:0.2   # a mixture
uv run scripts/pretrain.py resume runs/my_run
uv run scripts/pretrain.py extend runs/my_run/final.pt --run-name my_run_32k --rope-scale 32 --context 32768 --steps 400 --max-lr 1.5e-4 --batch-size 1 --accumulation-steps 16
uv run scripts/sample.py runs/my_run --prompt "It was the best of times"
uv run scripts/sample.py runs/my_run --draft runs/my_small_run --num-draft 4   # speculative decoding

uv run scripts/data_prep/build_sft_dataset.py --dataset smol_smoltalk
uv run scripts/sft.py runs/big_d1344 --run-name sft_v1                          # SFTConfig fields as flags
uv run scripts/sft.py resume runs/sft_v1                                        # continue from its last checkpoint
uv run scripts/sample.py runs/sft_v1 --prompt "What causes the seasons?"        # a chat reply
uv run scripts/chat.py runs/sft_v1                                              # chat in the browser (CUDA)
uv run scripts/chat.py runs/sft_v2 --context 32768                              # a longer window than SFT used (YaRN models)
uv run scripts/data_prep/build_rl_dataset.py --dataset gsm8k
uv run scripts/dapo.py runs/sft_v1 --run-name dapo_v1                           # DAPOConfig fields as flags
uv run scripts/profile_decode.py runs/sft_v1 --out profiles/my_decode/fp32      # decode speed and memory (CUDA)
```

On Modal (the data lives on the `llm-data` volume; run `uv run modal setup` once per machine to sign in):

```bash
uv run modal run --detach cloud/modal_data.py --step build --dataset pg19 --tokenizer gpt2
uv run modal run --detach cloud/modal_data.py --step build --dataset fineweb_edu --tokenizer gpt2 --max-files 10
uv run modal run --detach cloud/modal_train.py --args "new --run-name my_run"
uv run modal run cloud/modal_sample.py --args "runs/my_run --prompt 'Once upon a time'"
uv run modal deploy cloud/modal_train.py                       # once, and after code changes: the sweep calls it
uv run modal run --detach cloud/modal_sweep.py --phase lr      # see the script for the phases
uv run modal run --detach cloud/modal_sft.py --step build --dataset smol_smoltalk          # SFT data on the volume
uv run modal run --detach cloud/modal_sft.py --step train --args "runs/big_d1344 --run-name sft_v1"
uv run modal run --detach cloud/modal_sft.py --step train --args "resume runs/sft_v1"      # continue a stopped run
uv run modal run --detach cloud/modal_dapo.py --step build --dataset gsm8k
uv run modal run --detach cloud/modal_dapo.py --step train --args "runs/sft_v1 --run-name dapo_v1"
```
