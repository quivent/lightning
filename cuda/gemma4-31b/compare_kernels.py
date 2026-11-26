"""Alternate two 31B kernels on the same resident weights and check each output."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma4-e2b"))
from compare import TRIAL, timed
from runner import Gemma31B


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--include-prompts", type=Path, action="append", default=[])
    parser.add_argument("--candidate-followers", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    prompts = (
        {args.prompts.stem: args.prompts}
        if args.prompts
        else {
            "ref": TRIAL / "reference.json",
            "fresh": TRIAL / "receipts/fresh.json",
            "fresh2": TRIAL / "receipts/v2/fresh2.json",
        }
    )
    prompts.update({p.stem: p for p in args.include_prompts})
    inputs = [
        (name, i, row["prompt_ids"])
        for name, path in prompts.items()
        for i, row in enumerate(json.loads(path.read_text()))
    ]
    expected = {}
    for name in ("fp32.jsonl.gz", "extended-fp32.jsonl.gz"):
        with gzip.open(Path(__file__).parent / "receipts" / name, "rt") as file:
            expected.update(
                {
                    (r["set"], r["prompt"]): r["fp32_argmax"]
                    for r in map(json.loads, file)
                }
            )
    model = Gemma31B(args.data.resolve())
    kernels = {
        "baseline": model.kernel,
        "candidate": cp.RawModule(
            path=str(args.candidate.resolve()), enable_cooperative_groups=True
        ).get_function("lithos_forward"),
    }
    tables = {"baseline": (model.next4, model.pairs)}
    tables["candidate"] = (
        model.follower_overlay(args.candidate_followers)
        if args.candidate_followers
        else tables["baseline"]
    )
    for label, kernel in kernels.items():
        model.kernel = kernel
        model.next4, model.pairs = tables[label]
        model.run(inputs[0][2], 120)
    with args.output.open("x", buffering=1) as out:
        for rep in range(args.rounds):
            for index, (name, i, ids) in enumerate(inputs):
                order = list(kernels)
                if (rep + index) % 2:
                    order.reverse()
                for label in order:
                    model.kernel = kernels[label]
                    model.next4, model.pairs = tables[label]
                    first, first_s = timed(model.run, ids, 1)
                    full, full_s = timed(model.run, ids, 120)
                    gold = expected[name, i]
                    same = full["tokens"] == gold and first["tokens"] == gold[:1]
                    print(
                        json.dumps(
                            {
                                "backend": label,
                                "round": rep + 1,
                                "set": name,
                                "prompt": i,
                                "first_s": first_s,
                                "full_s": full_s,
                                "passes": full["passes"],
                                "accepted": full["accepted"],
                                "tokens": full["tokens"],
                                "matches_fp32": same,
                            }
                        ),
                        file=out,
                    )
                    if not same:
                        raise ValueError(
                            f"FP32 token mismatch for {label} on {name} prompt {i}"
                        )


if __name__ == "__main__":
    main()
