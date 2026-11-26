"""Time one unbatched request at a time with identical pretokenized prompts."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

TRIAL = Path(__file__).resolve().parents[2] / "reference/gemma4-e2b"


def make_runner(args, backend):
    if backend == "lithos":
        from run import Gemma

        if args.model == "31b":
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma4-31b"))
            from runner import Gemma31B

            model = Gemma31B(
                args.data.resolve(),
                followers=args.followers,
                nvfp4=args.nvfp4,
                assistant=(args.assistant_dir / "model.safetensors")
                if args.nvfp4
                else None,
                extra_proposal=args.extra_proposal,
                fourth_proposal=args.fourth_proposal,
            )
            return model.run
        else:
            model = Gemma(args.data.resolve())
        return lambda ids, count: model.run(ids, count)["tokens"]
    if backend == "llama.cpp":

        def llama(ids, count):
            request = {
                "prompt": ids,
                "n_predict": count,
                "temperature": 0,
                "ignore_eos": True,
                "return_tokens": True,
                "cache_prompt": False,
                "stream": False,
            }
            body = json.dumps(request).encode()
            endpoint = Request(
                args.url + "/completion",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urlopen(endpoint, timeout=180) as response:
                return json.load(response)["tokens"]

        return llama
    from vllm import LLM, SamplingParams

    spec = None
    if backend == "vllm-ngram":
        spec = {
            "method": "ngram_gpu",
            "num_speculative_tokens": 2,
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 3,
        }
    elif backend == "vllm-mtp":
        spec = {
            "method": "mtp",
            "model": str(args.assistant_dir.resolve()),
            "num_speculative_tokens": 2
            + int(args.extra_proposal == "assistant")
            + int(args.fourth_proposal == "assistant"),
        }
    engine = LLM(
        model=str(args.data.resolve() / "google"),
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=1,
        enable_prefix_caching=False,
        language_model_only=True,
        speculative_config=spec,
        gpu_memory_utilization={"paired": 0.45, "vllm-mtp": 0.84}.get(
            args.backend, 0.8
        ),
        kv_cache_memory_bytes=(256 << 20) if args.backend == "paired" else None,
    )

    def generate(ids, count):
        params = SamplingParams(
            temperature=0, max_tokens=count, ignore_eos=True, detokenize=False
        )
        result = engine.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        return list(result[0].outputs[0].token_ids)

    return generate


def timed(generate, ids, count):
    start = time.perf_counter()
    tokens = generate(ids, count)
    elapsed = time.perf_counter() - start
    ids_out = tokens["tokens"] if isinstance(tokens, dict) else tokens
    if len(ids_out) != count:
        raise RuntimeError(f"Requested {count} tokens, received {len(ids_out)}")
    return tokens, elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend",
        choices=["lithos", "llama.cpp", "vllm", "vllm-ngram", "vllm-mtp", "paired"],
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:17483")
    parser.add_argument(
        "--prompts", type=Path, help="Use a JSON list of examples with prompt_ids."
    )
    parser.add_argument(
        "--include-prompts",
        type=Path,
        action="append",
        default=[],
        help="Append another JSON prompt set to the same engine session.",
    )
    parser.add_argument("--model", choices=["e2b", "31b"], default="e2b")
    parser.add_argument(
        "--followers",
        type=Path,
        help="Use additional Gemma 31B Lightning follower tables",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--assistant-dir",
        type=Path,
        help="Local Hugging Face assistant directory for vllm-mtp",
    )
    parser.add_argument(
        "--nvfp4", type=Path, help="Lightning compressed-tensors Gemma checkpoint"
    )
    parser.add_argument(
        "--extra-proposal",
        choices=["history", "assistant"],
        help="Verify a fourth slot from history or one more assistant call",
    )
    parser.add_argument(
        "--fourth-proposal",
        choices=["history", "assistant"],
        help="Extend a three-assistant chain with one more proposal",
    )
    args = parser.parse_args()
    if args.fourth_proposal and (
        args.extra_proposal != "assistant"
        or (args.backend == "vllm-mtp" and args.fourth_proposal != "assistant")
    ):
        parser.error(
            "A fourth proposal requires three assistant proposals first, and vLLM supports a learned fourth proposal"
        )
    if args.extra_proposal and not (
        args.nvfp4
        or (args.backend == "vllm-mtp" and args.extra_proposal == "assistant")
    ):
        parser.error("Extra proposals require a compatible NVFP4 or vLLM assistant run")
    if args.nvfp4 and (
        args.model != "31b" or args.backend != "lithos" or not args.assistant_dir
    ):
        parser.error("--nvfp4 requires lithos, --model 31b and --assistant-dir")
    if args.backend == "vllm-mtp" and not args.assistant_dir:
        parser.error("vllm-mtp requires --assistant-dir")
    if args.followers and (
        args.model != "31b" or args.backend not in ("lithos", "paired")
    ):
        parser.error("--followers applies to Gemma 31B Lightning")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    backends = ["vllm", "lithos"] if args.backend == "paired" else [args.backend]
    runners = {name: make_runner(args, name) for name in backends}
    receipts = TRIAL / "receipts"
    sets = [
        ("ref", TRIAL / "reference.json"),
        ("fresh", receipts / "fresh.json"),
        ("fresh2", receipts / "v2/fresh2.json"),
    ]
    if args.prompts:
        sets = [(args.prompts.stem, args.prompts)]
    sets.extend((p.stem, p) for p in args.include_prompts)
    warmup = json.loads(sets[0][1].read_text())[0]["prompt_ids"]
    for runner in runners.values():
        timed(runner, warmup, 120)
    with args.output.open("x", buffering=1) as out:
        for repeat in range(args.rounds):
            for name, path in sets:
                for i, example in enumerate(json.loads(path.read_text())):
                    ids = example["prompt_ids"]
                    order = backends if (repeat + i) % 2 == 0 else backends[::-1]
                    for backend in order:
                        runner = runners[backend]
                        _, first_s = timed(runner, ids, 1)
                        tokens, full_s = timed(runner, ids, 120)
                        counters = {}
                        if isinstance(tokens, dict):
                            counters = {k: tokens[k] for k in ("passes", "accepted")}
                            tokens = tokens["tokens"]
                        row = {
                            "backend": backend,
                            "set": name,
                            "prompt": i,
                            "round": repeat + 1,
                            "first_s": first_s,
                            "full_s": full_s,
                            "decode_tps": 119 / (full_s - first_s),
                            "full_tps": 120 / full_s,
                            "tokens": tokens,
                            **counters,
                        }
                        print(json.dumps(row), file=out)
