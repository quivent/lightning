"""Bind the BF16 native Qwen MTP layer to the same lossless projection format."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma4-31b"))
from row_codec import load_row_codec, write_matrix


def bind(model, dest):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    keys = sorted(k for k in index if k.startswith("mtp."))
    if len(keys) != 15:
        raise ValueError("Unexpected Qwen MTP checkpoint")
    codec = load_row_codec(dest)
    layout = {}
    with (
        (dest / "packed.bin").open("wb") as pk,
        (dest / "exrow.bin").open("wb") as xr,
        (dest / "exent.bin").open("wb") as xe,
        (dest / "small.bin").open("wb") as sm,
    ):
        for key in keys:
            with safe_open(model / index[key], framework="pt") as shard:
                import torch

                x = shard.get_tensor(key)
                if x.dtype != torch.bfloat16:
                    raise ValueError(key)
                a = x.view(torch.uint16).numpy()
                if a.ndim == 2:
                    word, row, base = write_matrix(a, key, codec, pk, xr, xe)
                    layout[key] = {
                        "shape": list(a.shape),
                        "packed_word": word,
                        "exception_row": row,
                        "exponent_base": base,
                    }
                else:
                    layout[key] = {
                        "shape": list(a.shape),
                        "bf16_offset": sm.tell() // 2,
                    }
                    a.tofile(sm)
    (dest / "layout.json").write_text(json.dumps(layout, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as t:
        path = Path(t) / "pack"
        path.mkdir()
        bind(args.model, path)
        path.rename(args.output)
