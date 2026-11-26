"""Compare every learned text tensor in a BF16 llama.cpp GGUF with the Google checkpoint."""

import argparse
import collections
import json
from pathlib import Path

import gguf
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    reader = gguf.GGUFReader(args.gguf)
    tensors = {t.name: t for t in reader.tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GEMMA4, 60)
    checked = set()
    counts = collections.Counter()
    for path in sorted((args.data / "google").glob("*.safetensors")):
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
        for key, info in header.items():
            if not key.startswith("model.language_model."):
                continue
            name = key.replace("model.language_model.", "model.", 1)
            if name.endswith(".layer_scalar"):
                name += ".weight"
            mapped = names.get_name(name, try_suffixes=(".weight",))
            tensor = tensors[mapped]
            if info["dtype"] != "BF16" or list(reversed(tensor.shape)) != info["shape"]:
                raise ValueError(f"Type or shape mismatch for {key}")
            source = np.memmap(
                path,
                mode="r",
                dtype="<u2",
                offset=size + 8 + info["data_offsets"][0],
                shape=(int(np.prod(info["shape"])),),
            )
            kind = tensor.tensor_type.name
            if kind not in ("BF16", "F32"):
                raise ValueError(f"Unexpected type {kind} for {mapped}")
            bits = tensor.data.view(np.uint16 if kind == "BF16" else np.uint32).ravel()
            for i in range(0, len(bits), 1 << 22):
                want = source[i : i + (1 << 22)]
                if kind == "F32":
                    want = want.astype(np.uint32) << 16
                if not np.array_equal(bits[i : i + len(want)], want):
                    raise ValueError(f"Weight mismatch for {key} at block starting {i}")
            counts[kind] += 1
            counts["values"] += len(bits)
            checked.add(mapped)
    extra = sorted(tensors.keys() - checked)
    if (
        len(checked) != 832
        or counts["values"] != 30697345340
        or extra != ["rope_freqs.weight"]
    ):
        raise ValueError("Unexpected coverage of checkpoint and GGUF tensors")
    print(
        json.dumps(
            {
                "matching_tensors": len(checked),
                "types": dict(counts),
                "additional_gguf": extra,
            }
        )
    )


if __name__ == "__main__":
    main()
