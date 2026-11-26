"""Measure stock vLLM with native two-token MTP on the same Qwen inputs."""

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--mixed-nvfp4", type=Path, help="Use the mixed NVFP4/FP8 checkpoint on SM120"
    )
    args = p.parse_args()
    d = args.data.resolve()
    options = {}
    if args.mixed_nvfp4:
        options.update(
            kv_cache_dtype="bfloat16",
            kv_cache_memory_bytes=3 * 1024**3,
            attention_backend="TRITON_ATTN",
            kernel_config={
                "linear_backend_per_quant": {"nvfp4_w4a4": "flashinfer_b12x"}
            },
        )
    model = LLM(
        model=str(args.mixed_nvfp4.resolve() if args.mixed_nvfp4 else d / "model"),
        dtype="bfloat16",
        language_model_only=True,
        max_model_len=2048,
        max_num_seqs=1,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.76,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        **options,
    )
    rows = [
        json.loads(l)
        for f in ("baseline.jsonl", "additional.jsonl")
        for l in (d / f).read_text().splitlines()
    ]

    def generate(ids, n):
        t = time.perf_counter()
        tokens = list(
            model.generate(
                [{"prompt_token_ids": ids}],
                SamplingParams(
                    temperature=0, max_tokens=n, ignore_eos=True, detokenize=False
                ),
                use_tqdm=False,
            )[0]
            .outputs[0]
            .token_ids
        )
        return tokens, time.perf_counter() - t

    generate(rows[0]["prompt_ids"], 120)
    with args.output.open("x", buffering=1) as out:
        for row in rows:
            ids = row["prompt_ids"]
            first, ft = generate(ids, 1)
            tokens, full = generate(ids, 120)
            if len(tokens) != 120 or first != tokens[:1]:
                raise ValueError("Invalid greedy result")
            print(
                json.dumps(
                    {
                        "set": row["set"],
                        "prompt": row["prompt"],
                        "prompt_ids": ids,
                        "tokens": tokens,
                        "first_s": ft,
                        "full_s": full,
                    }
                ),
                file=out,
            )


if __name__ == "__main__":
    main()
