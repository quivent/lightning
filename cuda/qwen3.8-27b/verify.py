"""Score every generated Qwen token independently with unmodified Transformers layers in eager FP32."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--q3-pack", type=Path, help="Score reconstructed three-bit weights"
    )
    parser.add_argument(
        "--save-logits", type=Path, help="Directory for per-row FP32 logits"
    )
    parser.add_argument(
        "--compare-logits",
        type=Path,
        help="Reference logits keyed by the input and target token IDs",
    )
    args = parser.parse_args()
    if args.save_logits:
        args.save_logits.mkdir(exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cfg = AutoConfig.from_pretrained(args.model).text_config
    cfg._attn_implementation = "eager"
    index = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load(key):
        with safe_open(args.model / index[key], framework="pt") as shard:
            return shard.get_tensor(key).to("cuda", torch.float32)

    if args.q3_pack:
        from q3.reference import Q3Weights

        load = Q3Weights(args.q3_pack).load

    records = list(map(json.loads, args.requests.read_text().splitlines()))
    if not records:
        raise ValueError("No requests")
    language = "model.language_model."
    key = language + "embed_tokens.weight"
    batches = []
    if args.q3_pack:
        table = load(key)
    else:
        with safe_open(args.model / index[key], framework="pt") as shard:
            table = shard.get_tensor(key)
    for at in range(0, len(records), args.batch):
        rows = records[at : at + args.batch]
        ids = [r["prompt_ids"] + r["tokens"][:-1] for r in rows]
        length = max(map(len, ids))
        padded = torch.tensor(
            [r + [0] * (length - len(r)) for r in ids], device=table.device
        )
        batches.append(table[padded].to("cuda", torch.float32))
    del table
    rotary = Qwen3_5TextRotaryEmbedding(cfg).cuda()
    positions = {}
    for values in batches:
        length = values.shape[1]
        positions[length] = (
            rotary(values, torch.arange(length, device="cuda")[None, None]),
            torch.full((1, 1, length, length), -torch.inf, device="cuda").triu_(1),
        )
    for i, kind in enumerate(cfg.layer_types):
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(cfg, i)
        prefix = f"{language}layers.{i}."
        layer.load_state_dict(
            {k[len(prefix) :]: load(k) for k in index if k.startswith(prefix)},
            assign=True,
        )
        layer.eval()
        for j, values in enumerate(batches):
            rotation, mask = positions[values.shape[1]]
            batches[j] = layer(
                values,
                position_embeddings=rotation,
                attention_mask=mask if kind == "full_attention" else None,
            )
        del layer
    norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).cuda()
    norm.weight.copy_(load(language + "norm.weight"))
    head = load("lm_head.weight")
    with args.output.open("x") as out:
        for j, r in enumerate(records):
            start = len(r["prompt_ids"]) - 1
            hidden = norm(
                batches[j // args.batch][
                    j % args.batch, start : start + len(r["tokens"])
                ]
            )
            logits = F.linear(hidden, head)
            ids = logits.argmax(-1).tolist()
            stats = {}
            if args.save_logits or args.compare_logits:
                identity = json.dumps([r["prompt_ids"], r["tokens"]]).encode()
                filename = hashlib.sha256(identity).hexdigest() + ".pt"
                target = torch.tensor(r["tokens"], device="cuda")
                stats["nll_sum"] = F.cross_entropy(
                    logits, target, reduction="sum"
                ).item()
                if args.save_logits:
                    torch.save(logits.cpu(), args.save_logits / filename)
                if args.compare_logits and (args.compare_logits / filename).exists():
                    base = torch.load(
                        args.compare_logits / filename,
                        map_location="cuda",
                        weights_only=True,
                    )
                    stats["kl_sum"] = F.kl_div(
                        logits.log_softmax(-1),
                        base.log_softmax(-1),
                        log_target=True,
                        reduction="sum",
                    ).item()
                    stats["top1_agree"] = int(
                        (logits.argmax(-1) == base.argmax(-1)).sum()
                    )
                    stats["reference_nll_sum"] = F.cross_entropy(
                        base, target, reduction="sum"
                    ).item()

            mismatches = [
                i
                for i, (a, b) in enumerate(zip(ids, r["tokens"], strict=True))
                if a != b
            ]
            print(
                json.dumps(
                    {
                        "set": r["set"],
                        "prompt": r["prompt"],
                        "checked": len(ids),
                        **stats,
                        "mismatches": mismatches,
                        "fp32_argmax": ids,
                    }
                ),
                file=out,
            )


if __name__ == "__main__":
    main()
