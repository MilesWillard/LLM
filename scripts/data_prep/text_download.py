"""Hugging Face dataset -> plain-text shards in data/datasets/<ds>/text/<split>/ (~100 MB each).

  python text_download.py --dataset pg19
  python text_download.py --dataset fineweb_edu --max-files 1      # one source file (~2 GB of text)

Datasets and their splits are defined in llm/datasets.py. For a dataset with only a train split
(FineWeb-Edu), validation and test documents are held out by a hash of their id.

Text is for small datasets and for reading what you train on. To train on FineWeb-Edu, skip the text:
build_dataset.py (or cloud/modal_data.py) tokenizes straight from Hugging Face. All of 100BT as text
would be ~450 GB.
"""
import argparse

from llm.datasets import get_spec, open_stream, num_files, sources, iter_rows, split_of
from llm.paths import DATA_PATH

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dataset", required=True, help="a name from DATASETS in llm/datasets.py")
p.add_argument("--max-files", type=int, default=None, help="only the first N source files of each split")
p.add_argument("--mb-per-file", type=int, default=100)
args = p.parse_args()

spec = get_spec(args.dataset)
MAX_BYTES_PER_FILE = args.mb_per_file * (1024**2)


class TextShards:
    """Rolling text files for one split: a new file every MAX_BYTES_PER_FILE, at a document boundary."""
    def __init__(self, split):
        self.split, self.dir = split, DATA_PATH / args.dataset / 'text' / split
        self.dir.mkdir(parents=True, exist_ok=True)
        self.idx, self.bytes, self.f = 0, 0, None

    def write(self, text):
        encoded = len(text.encode("utf-8"))
        if self.f is not None and self.bytes + encoded > MAX_BYTES_PER_FILE:
            self.close()
            self.idx += 1
        if self.f is None:
            self.path = self.dir / f"{args.dataset}_{self.split}_{self.idx:04d}.txt"
            self.f, self.bytes = open(self.path, "w", encoding="utf-8"), 0
        self.f.write(text)
        self.bytes += encoded

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None
            print(f"Saved {self.path} ({self.bytes / (1024**2):.1f} MB)", flush=True)


outs = {}
for hf_split, our_split in sources(spec):
    stream = open_stream(spec, hf_split)
    n = num_files(stream)
    files = range(min(n, args.max_files)) if args.max_files else [None]  # None: the whole split in one stream
    for i in files:
        for row in iter_rows(spec, hf_split, i, stream=stream):
            split = split_of(row, spec, our_split)
            if split not in outs:
                outs[split] = TextShards(split)
            outs[split].write(row[spec.text_field] + "\n\n<|endoftext|>\n\n")  # separates documents cleanly
for out in outs.values():
    out.close()
