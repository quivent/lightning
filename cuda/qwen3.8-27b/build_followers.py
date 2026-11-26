"""Build the Qwen token follower tables from the public UltraChat training shard."""

import argparse
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "gemma4-31b"))
sys.path.insert(0, str(HERE / "gemma4-e2b"))
from followers import build, encode
from train_followers import assistant_text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    tokens = encode(tokenizer, assistant_text(args.parquet))
    args.output.mkdir()
    build([(tokens, 1)], args.output)
