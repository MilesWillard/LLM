"""Every project folder, defined once. Paths are absolute, so scripts work from any working directory."""
from pathlib import Path

LLM_PATH = Path(__file__).resolve().parent.parent  # the LLM folder
DATA_PATH = LLM_PATH / "data" / "datasets"         # data/datasets/<dataset>/{text,tokens/<tokenizer>}/<split>/
TOKENIZER_PATH = LLM_PATH / "data" / "tokenizers"  # data/tokenizers/<name>.json
RUNS_PATH = LLM_PATH / "runs"
PROFILES_PATH = LLM_PATH / "profiles"


def tokenizer_path(tokenizer):
    return TOKENIZER_PATH / f"{tokenizer}.json"
