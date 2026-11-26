"""Measure a resident Qwen3.8-27B vLLM server with Lightning prompts."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

TRIAL = Path(__file__).resolve().parents[2] / "reference/gemma4-e2b"


def post(url, params):
    request = Request(
        url, json.dumps(params).encode(), {"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:17492")
    parser.add_argument("--model", default="Qwen3.8-27B")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--prompts",
        type=Path,
        action="append",
        help="Use this prompt file (repeatable). Defaults to the original 18 prompts.",
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    def generate(ids, count):
        start = time.perf_counter()
        response = post(
            args.url + "/v1/completions",
            {
                "model": args.model,
                "prompt": ids,
                "temperature": 0,
                "max_tokens": count,
                "ignore_eos": True,
                "return_token_ids": True,
            },
        )
        elapsed = time.perf_counter() - start
        tokens = response["choices"][0]["token_ids"]
        if len(tokens) != count:
            raise ValueError(f"Expected {count} output tokens, got {len(tokens)}")
        return tokens, elapsed

    inputs = []
    suites = (
        ("ref", TRIAL / "reference.json"),
        ("fresh", TRIAL / "receipts/fresh.json"),
        ("fresh2", TRIAL / "receipts/v2/fresh2.json"),
    )
    if args.prompts:
        suites = [(path.stem, path) for path in args.prompts]
    for name, path in suites:
        for i, row in enumerate(json.loads(path.read_text())):
            text = row["prompt"] if "prompt" in row else row["text"]
            kind = row.get("kind", row.get("format"))
            if kind not in {"raw", "completion", "chat"}:
                raise ValueError(f"Unknown prompt format {kind!r}")
            request = (
                {"prompt": text}
                if kind in {"raw", "completion"}
                else {
                    "messages": [{"role": "user", "content": text}],
                    "add_generation_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )
            ids = post(args.url + "/tokenize", {"model": args.model, **request})[
                "tokens"
            ]
            inputs.append((name, i, ids))
    generate(inputs[0][2], 120)
    with args.output.open("x", buffering=1) as out:
        for rep in range(args.rounds):
            for name, index, ids in inputs:
                first, first_s = generate(ids, 1)
                tokens, full_s = generate(ids, 120)
                if tokens[:1] != first:
                    raise ValueError("Greedy first token changed between requests")
                print(
                    json.dumps(
                        {
                            "backend": "vllm",
                            "set": name,
                            "prompt": index,
                            "round": rep + 1,
                            "prompt_ids": ids,
                            "tokens": tokens,
                            "first_s": first_s,
                            "full_s": full_s,
                        }
                    ),
                    file=out,
                )


if __name__ == "__main__":
    main()
