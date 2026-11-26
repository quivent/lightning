"""Pack and bit-check the BF16 tensors of the Qwen3.8-27B text decoder."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gemma4-31b"))
from row_codec import load_row_codec, write_matrix


def bind(model, dest):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    names = sorted(
        k
        for k in index
        if k.startswith("model.language_model.") or k == "lm_head.weight"
    )
    config = json.loads((model / "config.json").read_text())["text_config"]
    if (
        len(names) != 851
        or config["hidden_size"] != 5120
        or len(config["layer_types"]) != 64
    ):
        raise ValueError("Unexpected Qwen decoder geometry")
    files = {}
    for filename in {index[k] for k in names}:
        path = model / filename
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
        files[filename] = (
            np.memmap(path, dtype=np.uint8, mode="r"),
            header,
            length + 8,
        )
    codec = load_row_codec(dest)
    tensors = {}
    total = 0
    with (
        (dest / "packed.bin").open("wb") as pk,
        (dest / "exrow.bin").open("wb") as xr,
        (dest / "exent.bin").open("wb") as xe,
        (dest / "small.bin").open("wb") as small,
    ):
        for key in names:
            mmap, header, start = files[index[key]]
            info = header[key]
            if info["dtype"] != "BF16":
                raise ValueError(f"Unexpected source type for {key}")
            shape = info["shape"]
            a = np.frombuffer(
                mmap, np.uint16, int(np.prod(shape)), start + info["data_offsets"][0]
            ).reshape(shape)
            total += a.size
            if a.ndim == 2:
                if a.shape[1] % 8 or a.shape[1] > 65536:
                    raise ValueError(f"Unexpected row width for {key}")
                offset, row_offset, base = write_matrix(a, key, codec, pk, xr, xe)
                tensors[key] = {
                    "shape": shape,
                    "packed_word": offset,
                    "exception_row": row_offset,
                    "exponent_base": base,
                }
            else:
                tensors[key] = {"shape": shape, "bf16_offset": small.tell() // 2}
                a.tofile(small)
    if total != 26_895_998_464:
        raise ValueError(f"Unexpected parameter count {total}")
    (dest / "layout.json").write_text(json.dumps(tensors, indent=2))
    print(
        json.dumps(
            {
                "tensors": len(names),
                "values": total,
                "packed_matrices": sum("packed_word" in v for v in tensors.values()),
                "bytes": {p.name: p.stat().st_size for p in sorted(dest.iterdir())},
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "pack"
        staged.mkdir()
        bind(args.model, staged)
        staged.rename(args.output)
