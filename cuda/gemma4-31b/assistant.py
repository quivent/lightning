"""Bind Google's BF16 Gemma 4 31B assistant to the persistent CUDA verifier."""

import json
from pathlib import Path

import cupy as cp
import numpy as np

REVISION = "627c5ec1458b9086b841a91e0512fd31fd2fbbf1"


def bind_assistant(model, checkpoint, cubin):
    names = [
        "pre_projection.weight",
        "post_projection.weight",
        "model.norm.weight",
        "model.embed_tokens.weight",
    ]
    shapes = [(1024, 10752), (5376, 1024), (1024,), (262144, 1024)]
    for layer in range(4):
        width = 512 if layer == 3 else 256
        for name, shape in [
            ("input_layernorm.weight", (1024,)),
            ("self_attn.q_proj.weight", (32 * width, 1024)),
            ("self_attn.q_norm.weight", (width,)),
            ("self_attn.o_proj.weight", (1024, 32 * width)),
            ("post_attention_layernorm.weight", (1024,)),
            ("pre_feedforward_layernorm.weight", (1024,)),
            ("mlp.gate_proj.weight", (8192, 1024)),
            ("mlp.up_proj.weight", (8192, 1024)),
            ("mlp.down_proj.weight", (1024, 8192)),
            ("post_feedforward_layernorm.weight", (1024,)),
            ("layer_scalar", (1,)),
        ]:
            names.append(f"model.layers.{layer}.{name}")
            shapes.append(shape)
    with Path(checkpoint).open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    offsets = []
    for name, shape in zip(names, shapes, strict=True):
        item = header[name]
        if item["dtype"] != "BF16" or item["shape"] != list(shape):
            raise ValueError(f"Unexpected assistant weight {name}: {item}")
        offsets.append(item["data_offsets"][0] // 2)
    data = np.memmap(checkpoint, mode="r", offset=8 + length, dtype=np.uint16)
    model.kernel = cp.RawModule(
        path=str(cubin), enable_cooperative_groups=True
    ).get_function("lithos_forward")
    model.extra_args = (
        cp.asarray(data),
        cp.asarray(offsets, dtype=cp.uint64),
        cp.empty(10752 + 3 * 16384, cp.float32),
        *((model.nv_inputs,) if hasattr(model, "nv_inputs") else ()),
    )
