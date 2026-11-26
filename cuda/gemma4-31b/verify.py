"""Teacher-force the recorded 31B trajectory with Google's model and FP32 arithmetic."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from accelerate import cpu_offload
from transformers import Gemma4ForConditionalGeneration

TRIAL = Path(__file__).resolve().parents[2] / "reference/gemma4-e2b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("--include-prompts", type=Path, action="append", default=[])
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive")
    sets = {
        "ref": TRIAL / "reference.json",
        "fresh": TRIAL / "receipts/fresh.json",
        "fresh2": TRIAL / "receipts/v2/fresh2.json",
        **{p.stem: p for p in args.include_prompts},
    }
    examples = {k: json.loads(p.read_text()) for k, p in sets.items()}
    opener = gzip.open if args.requests.suffix == ".gz" else open
    with opener(args.requests, "rt") as stream:
        records = [
            r
            for ln in stream
            if (r := json.loads(ln))["round"] == 1 and r["backend"] == "lithos"
        ]
    if not records:
        raise ValueError("No Lightning requests to verify")
    torch.set_float32_matmul_precision("highest")
    model = Gemma4ForConditionalGeneration.from_pretrained(
        args.data / "google",
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    if model.dtype != torch.float32:
        raise RuntimeError("FP32 model required")
    device = torch.device("cuda:0")
    cpu_offload(model, execution_device=device, offload_buffers=True)
    mismatches = 0
    with torch.inference_mode():
        for start in range(0, len(records), args.batch):
            group = records[start : start + args.batch]
            prompts = [examples[r["set"]][r["prompt"]]["prompt_ids"] for r in group]
            sequences = [ids + r["tokens"][:-1] for ids, r in zip(prompts, group)]
            length = max(map(len, sequences))
            ids = torch.zeros((len(group), length), dtype=torch.long, device=device)
            mask = torch.zeros_like(ids)
            for i, seq in enumerate(sequences):
                ids[i, : len(seq)] = torch.tensor(seq, device=device)
                mask[i, : len(seq)] = 1
            start_at = min(map(len, prompts)) - 1
            logits = model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                logits_to_keep=length - start_at,
            ).logits
            if logits.dtype != torch.float32:
                raise RuntimeError("FP32 logits required")
            for i, r in enumerate(group):
                scores = logits[
                    i, len(prompts[i]) - 1 - start_at : len(sequences[i]) - start_at
                ]
                expected = scores.argmax(-1).cpu().tolist()
                divergent = [
                    {
                        "position": j,
                        "cuda": c,
                        "fp32": f,
                        "margin": float(scores[j, f] - scores[j, c]),
                    }
                    for j, (c, f) in enumerate(zip(r["tokens"], expected, strict=True))
                    if c != f
                ]
                mismatches += len(divergent)
                print(
                    json.dumps(
                        {
                            "set": r["set"],
                            "prompt": r["prompt"],
                            "checked": len(expected),
                            "mismatches": divergent,
                            "fp32_argmax": expected,
                        }
                    ),
                    flush=True,
                )
            del logits
    raise SystemExit(int(mismatches != 0))


if __name__ == "__main__":
    main()
