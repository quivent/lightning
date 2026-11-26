#pragma once
#include <cuda_runtime.h>

struct Scores {
    float x, y, z;
    __device__ float operator[](unsigned slot) const { return slot == 0 ? x : (slot == 1 ? y : z); }
};

__device__ inline float warp_sum(float v) {
    for (int d = 16; d; d >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// Each lane decodes eight weights at a time and applies them to all three inputs.
// K/V and gate/up each reuse the same input tile across two independent tables.
struct PackedRow {
    const uint3 *weights;
    const uint *exceptions;
    uint base;
};

__device__ inline uint3 stream_weights(const uint3 *src) {
    const uint *w = reinterpret_cast<const uint *>(src);
    return make_uint3(__ldcs(w), __ldcs(w + 1), __ldcs(w + 2));
}

__device__ inline float expand_weight(uint code, uint base) {
    return __uint_as_float(((code & 0x800u) << 20) | ((base << 23) + ((code & 0x7ffu) << 16)));
}
__device__ inline void accumulate(Scores &v, float w, float x, float y, float z) {
    v.x = fmaf(w, x, v.x);
    v.y = fmaf(w, y, v.y);
    v.z = fmaf(w, z, v.z);
}
template <unsigned N>
__device__ __forceinline__ void dot_rows(const PackedRow (&tables)[N], const uint *entries, uint r,
                                         const float *in, uint columns, uint lane, uint stride,
                                         Scores (&out)[N]) {
    const float *x = in, *y = in + stride, *z = in + 2u * stride;
    for (uint j = lane; j < columns / 8u; j += 32u) {
        uint3 bits[N];
#pragma unroll
        for (uint n = 0; n < N; n++)
            bits[n] = stream_weights(tables[n].weights + j);
        const float4 x0 = reinterpret_cast<const float4 *>(x)[2 * j];
        const float4 y0 = reinterpret_cast<const float4 *>(y)[2 * j];
        const float4 z0 = reinterpret_cast<const float4 *>(z)[2 * j];
#pragma unroll
        for (uint n = 0; n < N; n++) {
            const uint3 u = bits[n];
            const uint base = tables[n].base;
            accumulate(out[n], expand_weight(u.x, base), x0.x, y0.x, z0.x);
            accumulate(out[n], expand_weight(u.x >> 12, base), x0.y, y0.y, z0.y);
            accumulate(out[n], expand_weight((u.x >> 24) | (u.y << 8), base), x0.z, y0.z, z0.z);
            accumulate(out[n], expand_weight(u.y >> 4, base), x0.w, y0.w, z0.w);
        }
        const float4 x1 = reinterpret_cast<const float4 *>(x)[2 * j + 1];
        const float4 y1 = reinterpret_cast<const float4 *>(y)[2 * j + 1];
        const float4 z1 = reinterpret_cast<const float4 *>(z)[2 * j + 1];
#pragma unroll
        for (uint n = 0; n < N; n++) {
            const uint3 u = bits[n];
            const uint base = tables[n].base;
            accumulate(out[n], expand_weight(u.y >> 16, base), x1.x, y1.x, z1.x);
            accumulate(out[n], expand_weight((u.y >> 28) | (u.z << 4), base), x1.y, y1.y, z1.y);
            accumulate(out[n], expand_weight(u.z >> 8, base), x1.z, y1.z, z1.z);
            accumulate(out[n], expand_weight(u.z >> 20, base), x1.w, y1.w, z1.w);
        }
    }
#pragma unroll
    for (uint n = 0; n < N; n++) {
        const uint *exceptions = tables[n].exceptions;
        for (uint k = exceptions[r] + lane, end = exceptions[r + 1]; k < end; k += 32u) {
            uint e = entries[k], c = e & 0xffffu;
            accumulate(out[n], __uint_as_float(e & 0xffff0000u), x[c], y[c], z[c]);
            accumulate(out[n], -__uint_as_float(tables[n].base << 23), x[c], y[c], z[c]);
        }
        out[n].x = warp_sum(out[n].x);
        out[n].y = warp_sum(out[n].y);
        out[n].z = warp_sum(out[n].z);
    }
}
__device__ inline PackedRow packed_row(const uint *pk, const ulong *desc, const uint *exrow, uint slot,
                                       uint r, uint cols) {
    return {reinterpret_cast<const uint3 *>(pk + desc[3u * slot]) + ((ulong)r * (cols / 8u)),
            exrow + desc[3u * slot + 1u], (uint)desc[3u * slot + 2u]};
}

__device__ inline Scores dot_one(PackedRow table, const uint *entries, uint row, const float *input,
                                 uint cols, uint lane, uint stride) {
    const PackedRow tables[] = {table};
    Scores result[1]{};
    dot_rows(tables, entries, row, input, cols, lane, stride, result);
    return result[0];
}
