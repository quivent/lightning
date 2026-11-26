"""Build Gemma 31B's extra follower bank or regenerate its training continuations."""

import argparse
import gzip
import json
import sys
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parent / "receipts"


def assistant_text(parquet):
    import pyarrow.parquet as pq

    size = 0
    for batch in pq.ParquetFile(parquet).iter_batches(
        batch_size=256, columns=["messages"]
    ):
        for row in batch.to_pylist():
            for message in row["messages"]:
                if message["role"] == "assistant":
                    text = message["content"]
                    yield text
                    size += len(text.encode())
                    if size > 40_000_000:
                        return


def generate(model, prompts, output):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=768,
        max_num_seqs=128,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.87,
        enable_prefix_caching=False,
    )
    params = SamplingParams(temperature=0, max_tokens=224, detokenize=False)
    with gzip.open(output, "xt") as out:
        for offset in range(0, len(prompts), 128):
            chunk = prompts[offset : offset + 128]
            results = llm.generate(
                [{"prompt_token_ids": r["prompt_ids"]} for r in chunk], params
            )
            for row, result in zip(chunk, results, strict=True):
                print(
                    json.dumps(
                        {
                            "source_id": row["source_id"],
                            "tokens": list(result.outputs[0].token_ids),
                        }
                    ),
                    file=out,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Write replacement teacher continuations",
    )
    parser.add_argument(
        "--parquet", type=Path, help="First train_sft shard of UltraChat 200k"
    )
    parser.add_argument(
        "--continuations", type=Path, default=RECEIPTS / "teacher.jsonl.gz"
    )
    args = parser.parse_args()
    with gzip.open(RECEIPTS / "teacher-prompts.json.gz", "rt") as f:
        prompts = json.load(f)
    if args.generate:
        generate(args.model, prompts, args.output)
        return
    if not args.parquet:
        parser.error("Building tables requires --parquet")
    import numpy as np
    from tokenizers import Tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma4-e2b"))
    from followers import build, encode

    ids = {r["source_id"]: r["prompt_ids"] for r in prompts}
    with gzip.open(args.continuations, "rt") as f:
        continuations = list(map(json.loads, f))
    if (
        len(ids) != len(continuations)
        or {r["source_id"] for r in continuations} != ids.keys()
    ):
        raise ValueError(
            "Training continuations must cover each frozen training prompt once"
        )
    sampled = np.concatenate(
        [
            np.array(ids[r["source_id"]] + r["tokens"] + [0xFFFFFFFF], np.uint32)
            for r in continuations
        ]
    )
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    corpus = encode(tokenizer, assistant_text(args.parquet))
    args.output.mkdir()
    build([(corpus, 1), (sampled, 96)], args.output)


if __name__ == "__main__":
    main()
