"""Compare SM120 NVFP4 projections against independent NumPy block quantization and FP64 dots."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cupy as cp
import numpy as np
from nvfp4 import DESCRIPTOR, tile_matrix

HARNESS = """
#include <cuda_bf16.h>
#include "packed_dot.cuh"
using T = __nv_bfloat16;
constexpr unsigned P=SLOTS, kW=5376, kSlot=27136;
__device__ float gelu(float x) { return 0.5f*x*(1+tanhf(0.7978845608f*(x+0.044715f*x*x*x))); }
#include "nvfp4.cuh"
extern "C" __global__ void check(const nvfp4::Matrix *m, const float *x, unsigned n,
                                 unsigned k, float *out, unsigned char *work, unsigned producer) {
  __shared__ float partial[32*16*P];
  const auto group = producer ? nvfp4::attention_result : nvfp4::attention_input;
  for (unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<P*k;i+=gridDim.x*blockDim.x)
    nvfp4::emit(x[i],m->input_global,nvfp4::buffer(work,group),i/k,i%k);
  cooperative_groups::this_grid().sync();
  nvfp4::project(*m,n,k,out,n,work,partial,false,0,producer ? 6 : 1,0);
}
"""


def check(model, kernel, slots, producer):
    with model.open("rb") as f:
        start = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(start))
    raw = np.memmap(model, mode="r", dtype=np.uint8)
    rng = np.random.default_rng(9481)
    levels = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    exp = np.arange(127) // 8
    mantissa = np.arange(127) % 8
    fp8 = np.where(
        exp == 0, mantissa / 512, (1 + mantissa / 8) * 2.0 ** (exp - 7)
    ).astype(np.float32)
    book = np.r_[levels, -levels]
    for layer, name in [
        (0, "self_attn.q_proj"),
        (5, "self_attn.k_proj"),
        (19, "mlp.gate_proj"),
        (59, "mlp.down_proj"),
    ]:
        key = f"model.language_model.layers.{layer}.{name}."

        def tensor(field, dtype, prefix=key):
            item = header[prefix + field]
            return np.ndarray(
                item["shape"],
                dtype,
                buffer=raw,
                offset=8 + start + item["data_offsets"][0],
            )

        packed = tensor("weight_packed", np.uint8)[128:192]
        ws = tensor("weight_scale", np.uint8)[128:192]
        ig = tensor("input_global_scale", np.float32)[0]
        wg = tensor("weight_global_scale", np.float32)[0]
        n, half = packed.shape
        k = half * 2
        x = rng.normal(0, 1, (slots, k)).astype(np.float32)
        x[0, :16] = 0
        bits = x.view(np.uint32)
        x = ((bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(
            np.float32
        )
        blocks = x.reshape(slots, -1, 16)
        scale = np.abs(blocks).max(-1) * (ig / np.float32(6))

        def nearest_even(value, lut):
            upper = np.searchsorted(lut, value).clip(1, len(lut) - 1)
            lower = upper - 1
            lo, hi = value - lut[lower], lut[upper] - value
            return np.where((lo < hi) | ((lo == hi) & ((lower % 2) == 0)), lower, upper)

        sx = fp8[nearest_even(scale, fp8)]
        multiplier = np.divide(ig, sx, out=np.zeros_like(sx), where=sx != 0)
        ax = np.abs(blocks * multiplier[:, :, None])
        dequant_x = (
            np.copysign(levels[nearest_even(ax, levels)], blocks) * sx[:, :, None]
        )
        codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(n, -1, 16)
        dequant_w = book[codes] * fp8[ws][:, :, None]
        alpha = np.float32(1 / ig) * np.float32(1 / wg)
        ref = (
            dequant_x.reshape(slots, k).astype(np.float64)
            @ dequant_w.reshape(n, k).astype(np.float64).T
            * alpha
        )
        w, s = tile_matrix(packed, ws)
        meta = np.array([(w.data.ptr, s.data.ptr, ig, alpha)], dtype=DESCRIPTOR)
        out = cp.empty((slots, n), cp.float32)
        kernel(
            (2,),
            (1024,),
            (
                cp.asarray(meta.view(np.uint8)),
                cp.asarray(x),
                np.uint32(n),
                np.uint32(k),
                out,
                cp.empty(4 * slots * (21504 // 2 + 21504 // 16), cp.uint8),
                np.uint32(producer),
            ),
        )
        error = np.abs(out.get() - ref)
        relative = float(np.linalg.norm(error) / np.linalg.norm(ref))
        print(
            json.dumps(
                {
                    "layer": layer,
                    "projection": name,
                    "columns": k,
                    "rows": n,
                    "slots": slots,
                    "producer": producer,
                    "relative_l2": relative,
                    "max_abs": float(error.max()),
                }
            ),
            flush=True,
        )
        if relative > 1e-3:
            raise ValueError("NVFP4 projection disagrees with independent reference")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--slots", type=int, choices=(3, 4, 5), default=3)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory) / "check.cu"
        cubin = src.with_suffix(".cubin")
        src.write_text(HARNESS)
        subprocess.run(
            [
                "nvcc",
                "-O3",
                f"-DSLOTS={args.slots}",
                "-arch=sm_120a",
                "-cubin",
                str(src),
                "-I" + str(here),
                "-I" + str(here.parent / "gemma4-e2b"),
                "-o",
                str(cubin),
            ],
            check=True,
        )
        kernel = cp.RawModule(
            path=str(cubin), enable_cooperative_groups=True
        ).get_function("check")
        for producer in (False, True):
            check(args.model, kernel, args.slots, producer)
