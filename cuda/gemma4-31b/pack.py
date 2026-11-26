"""Bind Google's dense 31B text tensors to the lossless three-slot CUDA layout."""

import argparse
import ctypes
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

LANE = Path(__file__).resolve().parent

ROLES = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.k_norm.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "post_feedforward_layernorm.weight",
    None,
    None,
    None,
    "layer_scalar",
]


def bind(model, dest):
    indexed = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    cfg = json.loads((model / "config.json").read_text())["text_config"]
    expected = {
        "num_hidden_layers": 60,
        "hidden_size": 5376,
        "num_attention_heads": 32,
        "num_key_value_heads": 16,
        "num_global_key_value_heads": 4,
        "intermediate_size": 21504,
        "attention_k_eq_v": True,
        "hidden_size_per_layer_input": 0,
        "sliding_window": 1024,
    }
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected 31B geometry")
    files = {}
    seen = set()
    for f in set(indexed.values()):
        path = model / f
        with path.open("rb") as handle:
            n = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(n))
        files[f] = (np.memmap(path, mode="r", dtype=np.uint8), header, n + 8)

    def tensor(key, shape):
        name = "model.language_model." + key
        shard, header, start = files[indexed[name]]
        info = header[name]
        if info["dtype"] != "BF16" or info["shape"] != list(shape):
            raise ValueError(f"Unexpected {name}: {info}")
        seen.add(name)
        return np.frombuffer(
            shard, np.uint16, np.prod(shape), start + info["data_offsets"][0]
        ).reshape(shape)

    libpath = dest / "pack_rows.so"
    subprocess.run(
        [
            "c++",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            str(LANE / "pack_rows.cpp"),
            "-o",
            str(libpath),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(libpath))
    func = lib.pack_rows
    ptr = ctypes.c_void_p
    func.argtypes = [ptr, ctypes.c_int, ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr]
    verify = lib.verify_rows
    verify.argtypes = [
        ptr,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ptr,
        ptr,
        ptr,
        ctypes.c_uint32,
    ]
    layout = np.zeros((60, 24), np.uint64)
    desc = np.zeros((1021, 3), np.uint64)
    with (
        (dest / "packed.bin").open("wb") as pk,
        (dest / "exrow.bin").open("wb") as xr,
        (dest / "exent.bin").open("wb") as xe,
        (dest / "norm.bin").open("wb") as norms,
    ):

        def matrix(slot, key, shape):
            a = tensor(key, shape)
            sample = a.ravel()[::257]
            counts = np.bincount((sample >> 7) & 255, minlength=256)
            base = int(
                np.convolve(counts, np.ones(16, dtype=np.int64), "valid").argmax()
            )
            desc[slot] = pk.tell() // 4, xr.tell() // 4, base
            offsets = [xe.tell() // 4]
            rows, cols = shape
            chunk = max(1, (1 << 21) // cols)
            for start in range(0, rows, chunk):
                block = a[start : start + chunk]
                words = np.empty((block.size // 8, 3), np.uint32)
                rc = np.empty(len(block), np.uint32)
                entries = np.empty(block.size, np.uint32)
                written = ctypes.c_uint32()
                func(
                    block.ctypes.data,
                    len(block),
                    cols,
                    base,
                    words.ctypes.data,
                    rc.ctypes.data,
                    entries.ctypes.data,
                    ctypes.byref(written),
                )
                entries = entries[: written.value]
                if not verify(
                    block.ctypes.data,
                    len(block),
                    cols,
                    base,
                    words.ctypes.data,
                    rc.ctypes.data,
                    entries.ctypes.data,
                    written.value,
                ):
                    raise ValueError(f"Lossless check failed for {key} at row {start}")
                words.tofile(pk)
                entries.tofile(xe)
                offsets.extend((offsets[-1] + np.cumsum(rc, dtype=np.uint64)).tolist())
            np.asarray(offsets, np.uint32).tofile(xr)

        for l, row in enumerate(layout):
            full = int(l % 6 == 5)
            hw = 512 if full else 256
            kvh = 4 if full else 16
            if cfg["layer_types"][l] != (
                "full_attention" if full else "sliding_attention"
            ):
                raise ValueError("Unexpected attention pattern")
            row[:4] = full, hw, 21504, l
            q = 32 * hw
            shapes = {
                1: (q, 5376),
                3: (kvh * hw, 5376),
                5: (kvh * hw, 5376),
                6: (5376, q),
                9: (21504, 5376),
                10: (21504, 5376),
                11: (5376, 21504),
            }
            for j, name in enumerate(ROLES):
                if name is None or (j == 5 and full):
                    continue
                key = f"layers.{l}.{name}"
                if j in shapes:
                    matrix(l * 17 + j, key, shapes[j])
                else:
                    row[4 + j] = norms.tell() // 2
                    tensor(
                        key, (1 if j == 16 else hw if j in (2, 4) else 5376,)
                    ).tofile(norms)
            print("Packed layer", l, flush=True)
        final_offset = norms.tell() // 2
        tensor("norm.weight", (5376,)).tofile(norms)
        matrix(1020, "embed_tokens.weight", (262144, 5376))
    if seen != {k for k in indexed if k.startswith("model.language_model.")}:
        raise ValueError("Unused or missing text weights")
    layout.tofile(dest / "layout.bin")
    desc.tofile(dest / "tab.bin")
    np.asarray([0, 0, 0, 0, final_offset], np.uint64).tofile(dest / "globals.bin")
    libpath.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    data = parser.parse_args().data.resolve()
    if (data / "pack").exists():
        parser.error("Pack already exists")
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        bind(data / "google", stage)
        stage.rename(data / "pack")
