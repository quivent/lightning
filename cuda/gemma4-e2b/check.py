"""Compare all stage-8 turns, including the late prose openings."""

import argparse
import json
from itertools import takewhile
from pathlib import Path

from run import TRIAL, Gemma


def prefix(actual, expected):
    return sum(
        1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(actual, expected))
    )


def read(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--device-timing", action="store_true")
    parser.add_argument("--groups", type=int)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    model = Gemma(args.data.resolve(), args.groups)
    receipts = TRIAL / "receipts"
    sets = {
        "ref": TRIAL / "reference.json",
        "fresh": receipts / "fresh.json",
        "fresh2": receipts / "v2/fresh2.json",
    }
    inconsistent = False
    for name, path in sets.items():
        metal = read(receipts / f"v2/{name}-kernel-1.json")
        mlx = read(receipts / f"v2/{name}-mlx-1.json")
        for i, item in enumerate(read(path)):
            ids = item["prompt_ids"]
            plain = model.run(ids, 120, False)
            for trial in range(args.rounds):
                first = model.run(ids, 1)
                full = model.run(ids, 120, device_timing=args.device_timing)
                same = full["tokens"] == plain["tokens"]
                inconsistent |= not same or full["tokens"] != metal[i]["tokens"]
                print(
                    json.dumps(
                        {
                            "set": name,
                            "prompt": i,
                            "round": trial + 1,
                            "same_as_no_guess": same,
                            "same_prefix_metal": prefix(
                                full["tokens"], metal[i]["tokens"]
                            ),
                            "same_prefix_mlx": prefix(full["tokens"], mlx[i]["tokens"]),
                            "passes": full["passes"],
                            "accepted": full["accepted"],
                            "first_ms": first["gpu_ms"],
                            "full_ms": full["gpu_ms"],
                            "decode_tps": 119000 / (full["gpu_ms"] - first["gpu_ms"]),
                            **{
                                k: full[k]
                                for k in (
                                    "through_first_pass_ms",
                                    "after_first_pass_ms",
                                    "tokens_after_first_pass",
                                )
                                if args.device_timing
                            },
                            "tokens": full["tokens"],
                        }
                    ),
                    flush=True,
                )
    raise SystemExit(int(inconsistent))
