"""Measure the decode interval inside the kernel for the context-length sweep."""

import argparse
import json
from pathlib import Path

import cupy as cp
from runner import Gemma31B


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("timing_cubin", type=Path)
    args = parser.parse_args()
    model = Gemma31B(args.data.resolve())
    model.kernel = cp.RawModule(
        path=str(args.timing_cubin.resolve()), enable_cooperative_groups=True
    ).get_function("lithos_forward")
    prompts = json.loads(args.prompts.read_text())
    model.run(prompts[0]["prompt_ids"], 120)
    for index, row in enumerate(prompts):
        result = model.run(row["prompt_ids"], 120, device_timing=True)
        print(
            json.dumps({"prompt": index, "length": len(row["prompt_ids"]), **result}),
            flush=True,
        )


if __name__ == "__main__":
    main()
