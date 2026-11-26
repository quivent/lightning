"""Build common-prefix Qwen quality inputs from BF16 generations and held-out WikiText."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16_generations", type=Path)
    parser.add_argument("wiki_test", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    records = [
        json.loads(line) for line in args.bf16_generations.read_text().splitlines()
    ]
    for record in records:
        record["set"] = "bf16-" + record["set"]
    passages = 0
    row_number = 0
    for batch in pq.ParquetFile(args.wiki_test).iter_batches(
        batch_size=128, columns=["text"]
    ):
        for text in batch.column(0).to_pylist():
            row_number += 1
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) < 64:
                continue
            records.append(
                {
                    "set": "wikitext-test",
                    "prompt": row_number,
                    "prompt_ids": ids[:1],
                    "tokens": ids[1:257],
                }
            )
            passages += 1
            if passages == 16:
                with args.output.open("x") as out:
                    for record in records:
                        print(json.dumps(record), file=out)
                return
    raise ValueError("Expected 16 passages with at least 64 tokens")


if __name__ == "__main__":
    main()
