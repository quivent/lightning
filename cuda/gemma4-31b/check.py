"""Check recorded Lightning generations with guessing disabled and cross the KV boundaries."""

import argparse
import gzip
import json
from pathlib import Path

from runner import Gemma31B

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parents[1] / "reference/gemma4-e2b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("requests", nargs="+", type=Path)
    parser.add_argument("--include-prompts", action="append", type=Path, default=[])
    parser.add_argument(
        "--nvfp4",
        type=Path,
        help="Use the compressed-tensors target and the assistant in data/assistant",
    )
    parser.add_argument("--extra-proposal", choices=["history", "assistant"])
    parser.add_argument(
        "--fourth-proposal",
        choices=["history", "assistant"],
        help="Extend a three-assistant chain with one more proposal",
    )
    args = parser.parse_args()
    paths = {
        "ref": TRIAL / "reference.json",
        "fresh": TRIAL / "receipts/fresh.json",
        "fresh2": TRIAL / "receipts/v2/fresh2.json",
        **{p.stem: p for p in args.include_prompts},
    }
    examples = {k: json.loads(p.read_text()) for k, p in paths.items()}
    model = Gemma31B(
        args.data.resolve(),
        nvfp4=args.nvfp4,
        extra_proposal=args.extra_proposal,
        fourth_proposal=args.fourth_proposal,
        assistant=(args.data / "assistant/model.safetensors") if args.nvfp4 else None,
    )

    def check(name, index, ids, full):
        plain = model.run(ids, len(full["tokens"]), guessing=False)
        positions = len(ids) + len(full["tokens"]) - 1
        same = plain["tokens"] == full["tokens"]
        counted = full["passes"] + full["accepted"] == plain["passes"] == positions
        print(
            json.dumps(
                {
                    "set": name,
                    "prompt": index,
                    "prompt_length": len(ids),
                    "output_count": len(full["tokens"]),
                    "tokens": plain["tokens"],
                    "same_as_no_guess": same,
                    "valid_counts": counted,
                    "passes": full["passes"],
                    "accepted": full["accepted"],
                    "no_guess_ms": plain["gpu_ms"],
                }
            ),
            flush=True,
        )
        if not same or not counted:
            raise ValueError("Token or pass mismatch")

    for path in args.requests:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row["round"] == 1 and row["backend"] == "lithos":
                    name, index = row["set"], row["prompt"]
                    check(name, index, examples[name][index]["prompt_ids"], row)

    passage = [t for r in examples["fresh"] for t in r["prompt_ids"][1:]]
    for length, count in ((1023, 4), (2048, 1)):
        ids = [2] + (passage * (1 + length // len(passage)))[: length - 1]
        check("boundary", length, ids, model.run(ids, count))


if __name__ == "__main__":
    main()
