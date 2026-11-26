"""Score every generated Qwen token independently with unmodified Transformers layers in eager FP32."""

import argparse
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
    args = parser.parse_args()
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

    records = list(map(json.loads, args.requests.read_text().splitlines()))
    if not records:
        raise ValueError("No requests")
    language = "model.language_model."
    key = language + "embed_tokens.weight"
    batches = []
    with safe_open(args.model / index[key], framework="pt") as shard:
        table = shard.get_tensor(key)
        for at in range(0, len(records), args.batch):
            rows = records[at : at + args.batch]
            ids = [r["prompt_ids"] + r["tokens"][:-1] for r in rows]
            length = max(map(len, ids))
            padded = torch.tensor([r + [0] * (length - len(r)) for r in ids])
            batches.append(table[padded].to("cuda", torch.float32))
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
            ids = F.linear(hidden, head).argmax(-1).tolist()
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
                        "mismatches": mismatches,
                        "fp32_argmax": ids,
                    }
                ),
                file=out,
            )


if __name__ == "__main__":
    main()
