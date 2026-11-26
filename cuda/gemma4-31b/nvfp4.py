"""Bind the Red Hat compressed-tensors NVFP4 Gemma text checkpoint directly to CUDA."""

import json

import cupy as cp
import numpy as np
from pack import ROLES

DESCRIPTOR = np.dtype(
    [("weights", "u8"), ("scales", "u8"), ("input_global", "f4"), ("alpha", "f4")],
    align=True,
)


def tile_matrix(packed, scales):
    """Arrange each 16x64 MMA tile in warp lane and register order."""
    rows, half_columns = packed.shape
    k_tiles = half_columns // 32
    w = cp.asarray(packed).view(cp.uint32).reshape(rows // 16, 2, 8, k_tiles, 2, 4)
    sf = cp.asarray(scales).view(cp.uint32).reshape(rows // 16, 2, 8, k_tiles)
    return cp.ascontiguousarray(w.transpose(0, 3, 2, 5, 4, 1)), cp.ascontiguousarray(
        sf.transpose(0, 3, 2, 1)
    )


def bind_nvfp4(model, checkpoint):
    config = json.loads((checkpoint.parent / "config.json").read_text())
    text = config["text_config"]
    if not text.get("tie_word_embeddings") or text["layer_types"] != [
        "full_attention" if i % 6 == 5 else "sliding_attention" for i in range(60)
    ]:
        raise ValueError(
            "Expected tied embeddings and the Gemma 31B attention schedule"
        )
    with checkpoint.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    raw = np.memmap(checkpoint, mode="r", dtype=np.uint8)
    model.nv_arrays = []
    matrices = np.zeros(60 * 17, DESCRIPTOR)
    layout = np.zeros((60, 24), np.uint64)
    norms = []
    norm_offset = 0
    seen = set()

    def tensor(name, dtype, shape):
        key = "model.language_model." + name
        info = header[key]
        if info["dtype"] != dtype or info["shape"] != list(shape):
            raise ValueError(f"Unexpected tensor {key}: {info}")
        seen.add(key)
        return np.frombuffer(
            raw,
            {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8}[
                dtype
            ],
            int(np.prod(shape)),
            size + 8 + info["data_offsets"][0],
        ).reshape(shape)

    def device(array):
        x = cp.asarray(array)
        model.nv_arrays.append(x)
        return x.data.ptr

    def norm(name, shape):
        nonlocal norm_offset
        value = tensor(name, "BF16", shape)
        offset = norm_offset
        norms.append(value)
        norm_offset += value.size
        return offset

    for layer, row in enumerate(layout):
        full = layer % 6 == 5
        width = 512 if full else 256
        kv_dim = (4 if full else 16) * width
        row[:4] = int(full), width, 21504, layer
        hidden = 5376
        qdim = 32 * width
        shapes = {
            1: (qdim, hidden),
            3: (kv_dim, hidden),
            5: (kv_dim, hidden),
            6: (hidden, qdim),
            9: (21504, hidden),
            10: (21504, hidden),
            11: (hidden, 21504),
        }
        scales = {}
        for role, name in enumerate(ROLES):
            if name is None or (role == 5 and full):
                continue
            key = f"layers.{layer}.{name}"
            if role not in shapes:
                row[4 + role] = norm(
                    key, (1 if role == 16 else width if role in (2, 4) else hidden,)
                )
                continue
            r, c = shapes[role]
            base = key.removesuffix("weight")
            desc = matrices[layer * 17 + role]
            packed, block_scales = tile_matrix(
                tensor(base + "weight_packed", "U8", (r, c // 2)),
                tensor(base + "weight_scale", "F8_E4M3", (r, c // 16)),
            )
            desc["weights"] = device(packed)
            desc["scales"] = device(block_scales)
            scales[role] = [
                float(tensor(base + s, "F32", (1,))[0])
                for s in ("input_global_scale", "weight_global_scale")
            ]
        # vLLM merges Q/K/V and gate/up before resolving one global scale per fused matrix.
        for roles in ((1, 3) if full else (1, 3, 5), (6,), (9, 10), (11,)):
            ig, wg = np.max([scales[r] for r in roles], axis=0)
            if not np.isfinite([ig, wg]).all() or min(ig, wg) <= 0:
                raise ValueError(f"Invalid scales in layer {layer}")
            for role in roles:
                matrices[layer * 17 + role]["input_global"] = ig
                matrices[layer * 17 + role]["alpha"] = np.float32(1 / ig) * np.float32(
                    1 / wg
                )

    embedding = cp.asarray(tensor("embed_tokens.weight", "BF16", (262144, 5376)))
    final = norm("norm.weight", (5376,))
    if seen != {k for k in header if k.startswith("model.language_model.")}:
        raise ValueError("Unexpected or missing Gemma text tensors")
    small = cp.asarray(np.concatenate(norms))
    model.weights = [small, small]
    model.layout = cp.asarray(layout)
    model.globals = cp.asarray([0, 0, 0, 0, final], dtype=cp.uint64)
    model.pack = [embedding, cp.asarray(matrices.view(np.uint8)), small, small]
    # The score shares four input groups. Older cubins use one input buffer per block.
    model.nv_inputs = cp.empty(
        max(model.groups, 4) * model.slots * (21504 // 2 + 21504 // 16), cp.uint8
    )
