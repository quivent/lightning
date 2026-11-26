"""Exercise speculative acceptance, sliding-window boundaries and the KV cache limit."""

import argparse
import json
from pathlib import Path

import cupy as cp
from run import MAX_POS, Gemma


def cases():
    holdout = json.loads((Path(__file__).parent / "receipts/holdout.json").read_text())
    passage = [t for row in holdout for t in row["prompt_ids"][1:]]
    for length, count, groups in (
        (1, 1, 1),
        (2, 2, 7),
        (3, 3, 16),
        (23, 13, 23),
        (48, 32, 24),
        (127, 128, 128),
        (509, 8, 128),
        (511, 8, 128),
        (512, 8, 128),
        (513, 32, 128),
        (1024, 32, 128),
        (1929, 120, 128),
        (2048, 1, 128),
    ):
        prompt = [2] + (passage * ((length + len(passage) - 1) // len(passage)))[
            : length - 1
        ]
        yield prompt, count, groups
    # Probe the extremes of the token-ID range through the normal runner.
    yield [2, 0, 262143, 0, 262142], 16, 128


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--reference-cubin", type=Path, required=True)
    args = parser.parse_args()
    model = Gemma(args.data.resolve())
    candidate = model.kernel
    reference = cp.RawModule(
        path=str(args.reference_cubin.resolve()), enable_cooperative_groups=True
    ).get_function("lithos_forward")
    max_groups = model.groups
    for ids, count, groups in cases():
        model.groups = max_groups
        model.kernel = reference
        expected = model.run(ids, count, False)
        model.groups = min(groups, max_groups)
        model.kernel = candidate
        plain = model.run(ids, count, False)
        guess = model.run(ids, count)
        positions = len(ids) + count - 1
        result = {
            "length": len(ids),
            "count": count,
            "groups": model.groups,
            "tokens": guess["tokens"],
            "passes_with": guess["passes"],
            "passes_without": plain["passes"],
            "accepted": guess["accepted"],
            "same_as_checkpoint": plain["tokens"] == expected["tokens"],
            "same_as_no_guess": guess["tokens"] == plain["tokens"],
        }
        print(json.dumps(result), flush=True)
        if not (
            result["same_as_checkpoint"]
            and result["same_as_no_guess"]
            and plain["passes"] == positions == guess["passes"] + guess["accepted"]
        ):
            raise SystemExit("Token or pass accounting mismatch")
    for ids, count in (([], 1), ([2], 0), ([2], MAX_POS + 1), ([262144], 1), ([-1], 1)):
        try:
            model.run(ids, count)
        except ValueError:
            continue
        raise SystemExit("Invalid input was accepted")
