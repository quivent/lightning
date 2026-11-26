"""Pool matched request times and resample prompt blocks for a paired decode interval."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def summarize(path, sets, engine, baseline):
    opener = gzip.open if path.suffix == ".gz" else open
    grouped = {}
    with opener(path, "rt") as handle:
        for line in handle:
            row = json.loads(line)
            if (sets and row["set"] not in sets) or row["backend"] not in (
                engine,
                baseline,
            ):
                continue
            key = (row["set"], row["prompt"], row["round"])
            group = grouped.setdefault(key, {})
            if row["backend"] in group:
                raise ValueError(f"Duplicate timing at {key}")
            group[row["backend"]] = row
    if not grouped or any(set(g) != {engine, baseline} for g in grouped.values()):
        raise ValueError("Expected one timing from each engine per request")
    prompts = sorted({key[:2] for key in grouped})
    rounds = sorted({key[2] for key in grouped})
    if len(grouped) != len(prompts) * len(rounds):
        raise ValueError("Incomplete prompt-by-round matrix")

    counts = {len(row["tokens"]) for g in grouped.values() for row in g.values()}
    if len(counts) != 1:
        raise ValueError("Generation lengths differ")
    count = counts.pop()
    durations = []
    result = {"prompts": len(prompts), "rounds": len(rounds)}
    for backend in (engine, baseline):
        times = np.array(
            [
                [
                    (
                        grouped[*p, n][backend]["first_s"],
                        grouped[*p, n][backend]["full_s"],
                    )
                    for n in rounds
                ]
                for p in prompts
            ]
        )
        first, full = times[..., 0], times[..., 1]
        decode = full - first
        if (decode <= 0).any():
            raise ValueError("Nonpositive decode interval")
        result[backend] = {
            "decode_tps": (count - 1) / decode.mean(),
            "full_tps": count / full.mean(),
            "first_ms": 1000 * first.mean(),
        }
        durations.append(decode)
    a, b = durations
    # Keep all repetitions of a prompt together to avoid counting them as independent prompts.
    rng = np.random.default_rng(5090)
    sample = rng.integers(0, len(prompts), (10000, len(prompts)))
    ratios = b.mean(1) / a.mean(1)
    resampled = b.mean(1)[sample].sum(1) / a.mean(1)[sample].sum(1)
    result.update(
        decode_ratio=b.sum() / a.sum(),
        prompt_bootstrap_interval=np.quantile(resampled, [0.025, 0.975]).tolist(),
        per_round_ratio=(b.sum(0) / a.sum(0)).tolist(),
        per_prompt_ratio_range=[float(ratios.min()), float(ratios.max())],
        prompts_faster=int((ratios > 1).sum()),
        prompts_at_least_50_percent_faster=int((ratios >= 1.5).sum()),
        matching_requests=sum(
            g[engine]["tokens"] == g[baseline]["tokens"] for g in grouped.values()
        ),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--sets", nargs="+")
    parser.add_argument("--engine", default="lithos")
    parser.add_argument("--baseline", default="vllm")
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.input, args.sets, args.engine, args.baseline), indent=2
        )
    )
