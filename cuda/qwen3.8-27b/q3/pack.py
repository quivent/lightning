"""Encode Qwen text projection rows in groups of 128 on the selected CUDA device."""

import argparse
import ctypes
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def bind(model, output, library):
    index = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    names = sorted(
        k
        for k in index
        if k.startswith("model.language_model.") or k == "lm_head.weight"
    )
    if len(names) != 851:
        raise ValueError("Expected the 851 Qwen3.8-27B text tensors")
    encode = ctypes.CDLL(str(library.resolve())).encode_groups
    ptr = ctypes.c_void_p
    encode.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_uint, ptr]
    stream = torch.cuda.current_stream().cuda_stream
    layout = {}
    total_values = 0
    matrices = 0
    stats = []
    with (
        (output / "codes.bin").open("wb") as words,
        (output / "scales.bin").open("wb") as scales,
        (output / "outliers.bin").open("wb") as exc,
        (output / "small.bin").open("wb") as small,
    ):
        for key in names:
            with safe_open(model / index[key], framework="pt") as shard:
                x = shard.get_tensor(key)
                if x.dtype != torch.bfloat16:
                    raise ValueError(key)
                shape = list(x.shape)
                total_values += x.numel()
                if x.ndim != 2:
                    layout[key] = {"shape": shape, "bf16_offset": small.tell() // 2}
                    x.view(torch.uint16).numpy().tofile(small)
                    continue
                if shape[1] % 128:
                    raise ValueError(f"Unaligned row: {key}")
                start = words.tell() // 4
                group = scales.tell() // 2
                layout[key] = {
                    "shape": shape,
                    "packed_word": start,
                    "group_offset": group,
                }
                flat = x.reshape(-1)
                matrices += 1
                for at in range(0, flat.numel(), 4 * 1024 * 1024):
                    chunk = flat[at : at + 4 * 1024 * 1024].to("cuda")
                    n = chunk.numel() // 128
                    packed = torch.empty((n, 12), device="cuda", dtype=torch.uint32)
                    scale = torch.empty(n, device="cuda", dtype=torch.float16)
                    outlier = torch.empty(n, device="cuda", dtype=torch.uint32)
                    status = encode(
                        *(v.data_ptr() for v in (chunk, packed, scale, outlier)),
                        n,
                        stream,
                    )
                    if status:
                        raise RuntimeError(f"CUDA encode returned {status}")
                    w = packed.cpu().numpy()
                    s = scale.cpu().numpy()
                    e = outlier.cpu().numpy()
                    if not np.isfinite(s).all():
                        raise ValueError(f"Nonfinite scale: {key}")
                    w.tofile(words)
                    s.tofile(scales)
                    e.tofile(exc)
                    if at == 0:
                        # Independently unpack 16 evenly spaced blocks per matrix, including the outlier.
                        ix = np.linspace(0, n - 1, min(n, 16), dtype=int)
                        a = chunk.view(torch.uint16).cpu().numpy().reshape(n, 128)[ix]
                        original = (a.astype(np.uint32) << 16).view(np.float32)
                        planes = w[ix].reshape(-1, 4, 3, 1)
                        bits = (planes >> np.arange(32, dtype=np.uint32)) & 1
                        mag = bits[:, :, 0, :] + 2 * bits[:, :, 1, :]
                        codebook = np.array([0.2451, 0.756, 1.3439, 2.152], np.float32)
                        q = (
                            codebook[mag]
                            * (1 - 2 * bits[:, :, 2, :].astype(np.float32))
                        ).reshape(-1, 128) * s[ix, None].astype(np.float32)
                        j = e[ix] & 127
                        assert np.array_equal(a[np.arange(len(ix)), j], e[ix] >> 16)
                        q[np.arange(len(ix)), j] = original[np.arange(len(ix)), j]
                        stats.append(
                            [
                                float(np.square(q - original).sum()),
                                float(np.square(original).sum()),
                                int(q.size),
                            ]
                        )
            if matrices % 50 == 0:
                print("Encoded", matrices, "matrices", flush=True)
    if total_values != 26_895_998_464 or matrices != 498:
        raise ValueError("Incomplete Qwen pack")
    (output / "layout.json").write_text(json.dumps(layout, indent=2))
    ss, energy, observed = np.asarray(stats).sum(axis=0)
    receipt = {
        "format": "Q3 groups of 128 with one BF16 outlier",
        "matrices": matrices,
        "values": total_values,
        "device": torch.cuda.get_device_name(),
        "sampled_values": int(observed),
        "sampled_relative_rms_error": float(np.sqrt(ss / energy)),
        "bytes": {p.name: p.stat().st_size for p in sorted(output.iterdir())},
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("library", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "pack"
        out.mkdir()
        bind(args.model, out, args.library)
        out.rename(args.output)
