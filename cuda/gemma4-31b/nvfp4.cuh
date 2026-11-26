#pragma once
#include <cuda_fp4.h>
#include <cuda_fp8.h>

// Each CTA quantizes its own copy of the three inputs. Each warp computes a
// K slice of a 16-output tile, using three columns of an m16n8k64 MMA.
namespace nvfp4 {
constexpr uint max_columns = 21504;
constexpr uint words_per_input = max_columns / 8;
constexpr uint input_bytes = 3 * (max_columns / 2 + max_columns / 16);

struct Matrix {
    const uint *weights;
    const uint *scales;
    float input_global;
    float alpha;
};

__device__ void project(const Matrix &m, const float *input, uint input_stride, uint rows, uint columns,
                        float *output, uint output_stride, unsigned char *workspace, float *partial,
                        bool multiply_gate = false, uint mirror_offset = 0) {
    const uint tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    unsigned char *data = workspace + blockIdx.x * input_bytes;
    uint *act = reinterpret_cast<uint *>(data);
    auto *sf = data + 3 * max_columns / 2;
    for (uint group = tid; group < 3 * (columns / 16); group += blockDim.x) {
        uint p = group / (columns / 16), idx = group % (columns / 16);
        float x[16], high = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            x[i] = float(T(input[p * input_stride + idx * 16 + i]));
            high = fmaxf(high, fabsf(x[i]));
        }
        __nv_fp8_e4m3 scale(high * (m.input_global / 6.0f));
        sf[p * (max_columns / 16) + idx] = scale.__x;
        const float multiplier = scale.__x ? m.input_global / float(scale) : 0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint bits = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                bits |= uint(__nv_cvt_float_to_fp4(x[half * 8 + i] * multiplier, __NV_E2M1, cudaRoundNearest))
                        << (4 * i);
            act[p * words_per_input + idx * 2 + half] = bits;
        }
    }
    __syncthreads();
    for (uint tile = blockIdx.x; tile < rows / 16; tile += gridDim.x) {
        const uint rr = 16 * tile + lane / 4, p = lane / 4, q = lane % 4;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (uint k = warp; k < columns / 64; k += 32) {
            const uint *w = m.weights + (ulong)rr * (columns / 8) + 8 * k + q;
            const uint *w8 = w + 8 * (columns / 8);
            const uint *x = act + (p % 3) * words_per_input + 8 * k + q;
            uint ws = m.scales[(ulong)(rr + 8 * (lane & 1)) * (columns / 64) + k];
            uint xs = reinterpret_cast<uint *>(sf)[(p % 3) * (max_columns / 64) + k];
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32."
                         "e2m1.e2m1.f32.ue4m3 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(w[0]), "r"(w8[0]), "r"(w[4]), "r"(w8[4]), "r"(x[0]), "r"(x[4]), "r"(ws),
                           "r"(xs));
        }
        if (q <= 1) {
            const uint i = (warp * 16 + lane / 4) * 3 + 2 * q;
            partial[i] = c0;
            partial[i + 24] = c2;
            if (!q) {
                partial[i + 1] = c1;
                partial[i + 25] = c3;
            }
        }
        __syncthreads();
        if (tid < 48) {
            float value = 0;
            for (uint w = 0; w < 32; ++w)
                value += partial[w * 48 + tid];
            value *= m.alpha;
            uint i = (tid % 3) * output_stride + 16 * tile + tid / 3;
            if (multiply_gate)
                value *= gelu(output[i]);
            output[i] = value;
            if (mirror_offset)
                output[i + mirror_offset] = value;
        }
        __syncthreads();
    }
}

__device__ Scores head(const T *table, uint row, const float *input, uint lane) {
    Scores sum{};
    const T *weights = table + (ulong)row * kW;
    for (uint i = lane; i < kW; i += 32)
        accumulate(sum, float(weights[i]), input[i], input[kSlot + i], input[2 * kSlot + i]);
    return {warp_sum(sum.x), warp_sum(sum.y), warp_sum(sum.z)};
}
} // namespace nvfp4
