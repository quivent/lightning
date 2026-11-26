"""Inspect vLLM's top five tokens at the first disagreement on a shared prefix."""

import argparse
import json
from pathlib import Path

from run import TRIAL, Gemma
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--include-prompts", type=Path, action="append", default=[])
    args = parser.parse_args()
    paths = [
        TRIAL / "reference.json",
        TRIAL / "receipts/fresh.json",
        TRIAL / "receipts/v2/fresh2.json",
        *args.include_prompts,
    ]
    data = args.data.resolve()
    engine = LLM(
        model=str(data / "google"),
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=1,
        enable_prefix_caching=False,
        language_model_only=True,
        gpu_memory_utilization=0.45,
        kv_cache_memory_bytes=256 << 20,
    )
    model = Gemma(data)
    params = SamplingParams(
        temperature=0, max_tokens=120, ignore_eos=True, detokenize=False, logprobs=5
    )
    for path in paths:
        for i, example in enumerate(json.loads(path.read_text())):
            ids = example["prompt_ids"]
            guess = model.run(ids, 120)
            plain = model.run(ids, 120, False)
            if guess["tokens"] != plain["tokens"]:
                raise RuntimeError(
                    f"Guessing disagrees with greedy CUDA at {path.stem}/{i}"
                )
            result = engine.generate(
                [{"prompt_token_ids": ids}], params, use_tqdm=False
            )[0].outputs[0]
            if len(result.token_ids) != 120 or len(result.logprobs) != 120:
                raise RuntimeError("Expected 120 generated IDs and score lists")
            different = next(
                (
                    j
                    for j, (a, b) in enumerate(zip(plain["tokens"], result.token_ids))
                    if a != b
                ),
                None,
            )
            row = {
                "set": path.stem,
                "prompt": i,
                "first_difference": different,
                "same_as_no_guess": True,
                "cuda_ids": plain["tokens"],
                "vllm_ids": list(result.token_ids),
            }
            if different is not None:
                top = result.logprobs[different]
                row["vllm_top_tokens"] = sorted(
                    (
                        {"id": token, "rank": item.rank, "logprob": item.logprob}
                        for token, item in top.items()
                    ),
                    key=lambda item: item["rank"],
                )
            print(json.dumps(row), flush=True)
