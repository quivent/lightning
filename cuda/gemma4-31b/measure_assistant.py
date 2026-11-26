"""Run full greedy requests with the persistent assistant and check the saved eager FP32 decisions."""

import argparse
import gzip
import json
import time
from pathlib import Path

from assistant import bind_assistant
from runner import Gemma31B


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()
    d = args.data.resolve()
    here = Path(__file__).resolve().parent
    trial = here.parents[1] / "reference/gemma4-e2b"
    previous = here.parent / "gemma4-e2b/receipts"
    files = {
        "ref": trial / "reference.json",
        "fresh": trial / "receipts/fresh.json",
        "fresh2": trial / "receipts/v2/fresh2.json",
        "holdout": previous / "holdout.json",
        "confirmation": previous / "confirmation.json",
        "extended": here / "receipts/extended.json",
        "context-sweep": d / "context-sweep.json",
    }
    rows = [
        (n, i, r["prompt_ids"])
        for n, f in files.items()
        for i, r in enumerate(json.loads(f.read_text()))
    ]
    gold = {}
    for f in ["fp32.jsonl.gz", "extended-fp32.jsonl.gz"]:
        with gzip.open(here / "receipts" / f, "rt") as stream:
            for r in map(json.loads, stream):
                gold[r["set"], r["prompt"]] = r["fp32_argmax"]
    m = Gemma31B(d)
    bind_assistant(
        m, d / "mtp-trial/assistant.safetensors", d / "mtp-trial/assistant.cubin"
    )
    m.run(rows[0][2], 12)
    with args.output.open("x", buffering=1) as out:
        for rep in range(args.rounds):
            for name, i, ids in rows if rep == 0 else reversed(rows):
                if rep and name == "context-sweep":
                    continue
                t = time.perf_counter()
                first = m.run(ids, 1)
                ft = time.perf_counter() - t
                t = time.perf_counter()
                full = m.run(ids, 120)
                elapsed = time.perf_counter() - t
                match = (
                    full["tokens"] == gold[name, i]
                    and first["tokens"] == gold[name, i][:1]
                )
                print(
                    json.dumps(
                        {
                            "set": name,
                            "prompt": i,
                            "round": rep + 1,
                            "first_s": ft,
                            "full_s": elapsed,
                            "passes": full["passes"],
                            "accepted": full["accepted"],
                            "matches_fp32": match,
                            "tokens": full["tokens"],
                        }
                    ),
                    file=out,
                )
                if not match:
                    raise RuntimeError(f"FP32 mismatch on {name} {i}")


if __name__ == "__main__":
    main()
