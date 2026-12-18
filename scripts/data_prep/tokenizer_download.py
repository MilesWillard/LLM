from tokenizers import Tokenizer
from llm.paths import TOKENIZER_PATH

NAME = 'gpt2'

TOKENIZER_PATH.mkdir(parents=True, exist_ok=True)

tokenizer = Tokenizer.from_pretrained("gpt2")

tokenizer.add_special_tokens(["<|im_start|>",
                     "<|im_end|>","<|user|>","<|assistant|>","<|think|>"])

tokenizer.save(str(TOKENIZER_PATH / f'{NAME}.json'))