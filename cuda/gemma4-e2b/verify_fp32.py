"""Teacher-force recorded Lightning outputs through the official model in eager FP32."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from run import TRIAL
from transformers import Gemma4ForConditionalGeneration


def prompts(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--include-prompts", type=Path, action="append", default=[])
    args = parser.parse_args()
    paths = {
        "ref": TRIAL / "reference.json",
        "fresh": TRIAL / "receipts/fresh.json",
        "fresh2": TRIAL / "receipts/v2/fresh2.json",
        **{p.stem: p for p in args.include_prompts},
    }
    opener = gzip.open if args.requests.suffix == ".gz" else open
    with opener(args.requests, "rt") as f:
        cuda = {
            (r["set"], r["prompt"]): r["tokens"]
            for line in f
            if (r := json.loads(line))["backend"] == "lithos" and r["round"] == 1
        }
    torch.set_float32_matmul_precision("highest")
    model = (
        Gemma4ForConditionalGeneration.from_pretrained(
            args.data.resolve() / "google",
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        .to("cuda")
        .eval()
    )
    if model.dtype != torch.float32:
        raise RuntimeError("Expected float32 weights")
    with torch.inference_mode():
        for name, path in paths.items():
            for i, sample in enumerate(prompts(path)):
                expected = cuda[name, i]
                ids = sample["prompt_ids"] + expected[:-1]
                inputs = torch.tensor([ids], device="cuda")
                logits = model(
                    input_ids=inputs, use_cache=False, logits_to_keep=len(expected)
                ).logits[0]
                best = logits.argmax(dim=-1)
                actual = best.cpu().tolist()
                expected_tensor = torch.tensor(expected, device="cuda")
                margins = (
                    (
                        logits.gather(-1, best[:, None])
                        - logits.gather(-1, expected_tensor[:, None])
                    )
                    .flatten()
                    .cpu()
                    .tolist()
                )
                mismatches = [
                    {"position": j, "cuda": a, "fp32": b, "logit_gap": margins[j]}
                    for j, (a, b) in enumerate(zip(expected, actual, strict=True))
                    if a != b
                ]
                print(
                    json.dumps(
                        {
                            "set": name,
                            "prompt": i,
                            "checked": len(actual),
                            "mismatches": mismatches,
                            "fp32_argmax": actual,
                        }
                    ),
                    flush=True,
                )
