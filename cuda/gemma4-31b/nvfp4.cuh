#pragma once
#include <cooperative_groups.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

// Each projection group shares one packed activation across the resident grid.
namespace nvfp4 {
constexpr uint max_columns = 21504;
constexpr uint words_per_input = max_columns / 8;
constexpr uint input_bytes = P * (max_columns / 2 + max_columns / 16);

struct Matrix {
    const uint *weights;
    const uint *scales;
    float input_global;
    float alpha;
};

enum InputGroup : unsigned { attention_input, attention_result, mlp_input, mlp_result };

__device__ unsigned char *buffer(unsigned char *workspace, InputGroup group) {
    return workspace + group * input_bytes;
}

// One half-warp packs the sixteen values that share a block scale.
__device__ void emit(float x, float global_scale, unsigned char *buffer, uint slot, uint col) {
    const uint mask = __activemask();
    x = float(T(x));
    float hi = fabsf(x);
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
        hi = fmaxf(hi, __shfl_xor_sync(mask, hi, offset, 16));
    const __nv_fp8_e4m3 scale(hi * (global_scale / 6.0f));
    const float mult = scale.__x ? global_scale / float(scale) : 0;
    uint word = uint(__nv_cvt_float_to_fp4(x * mult, __NV_E2M1, cudaRoundNearest)) << (4 * (col % 8));
#pragma unroll
    for (int offset = 4; offset; offset /= 2)
        word |= __shfl_xor_sync(mask, word, offset, 8);
    if (col % 8 == 0)
        reinterpret_cast<uint *>(buffer)[slot * words_per_input + col / 8] = word;
    if (col % 16 == 0)
        buffer[P * max_columns / 2 + slot * (max_columns / 16) + col / 16] = scale.__x;
}

// The block that owns a slot uses the original warp and block reduction order.
__device__ float inverse_rms(const float *row, uint width, float *partial) {
    const uint tid = threadIdx.x;
    float ss = 0;
    for (uint i = tid; i < width; i += blockDim.x)
        ss += row[i] * row[i];
    ss = warp_sum(ss);
    if (tid % 32 == 0)
        partial[tid / 32] = ss;
    __syncthreads();
    float total = 0;
    for (uint warp = 0; warp < blockDim.x / 32; ++warp)
        total += partial[warp];
    return rsqrtf(total / float(width) + 1e-6f);
}

__device__ void normalize_slots(float *state, const T *weight, float *partial, unsigned char *packed,
                                float global_scale) {
    for (uint slot = blockIdx.x; slot < P; slot += gridDim.x) {
        float *row = state + slot * kSlot;
        float rs = inverse_rms(row, kW, partial);
        for (uint i = threadIdx.x; i < kW; i += blockDim.x) {
            float value = row[i] * rs * float(weight[i]);
            if (packed)
                emit(value, global_scale, packed, slot, i);
            else
                row[kW + i] = value;
        }
        __syncthreads();
    }
}

__device__ void add_residual(float *state, const float *rows, uint stride, const T *weight, float after,
                             float *partial) {
    for (uint slot = blockIdx.x; slot < P; slot += gridDim.x) {
        const float *row = rows + slot * stride;
        float *residual = state + slot * kSlot;
        float rs = inverse_rms(row, kW, partial);
        for (uint i = threadIdx.x; i < kW; i += blockDim.x)
            residual[i] = (residual[i] + row[i] * rs * float(weight[i])) * after;
        __syncthreads();
    }
}

__device__ void project(const Matrix &m, uint rows, uint columns, float *output, uint output_stride,
                        unsigned char *workspace, float *partial, bool multiply_gate, uint mirror_offset,
                        uint role, float down_input_scale) {
    const uint tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const InputGroup input_group = role < 6    ? attention_input
                                   : role == 6 ? attention_result
                                   : role < 11 ? mlp_input
                                               : mlp_result;
    unsigned char *data = buffer(workspace, input_group);
    uint *act = reinterpret_cast<uint *>(data);
    auto *sf = data + P * max_columns / 2;
    // Q/K/V share a normalized input and global scale, as do gate/up.
    // Attention and gated MLP results arrive packed from their producers.
    if (role == 1 || role == 9)
        cooperative_groups::this_grid().sync();
    else
        __syncthreads();
    __shared__ float ordered[16 * P];
    for (uint tile = blockIdx.x; tile < rows / 16; tile += gridDim.x) {
        const uint p = lane / 4, q = lane % 4;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (uint k = warp; k < columns / 64; k += 32) {
            const ulong fragment = (ulong)tile * (columns / 64) + k;
            // Stream each weight fragment once and favor the shared activation in L1.
            uint4 w;
            asm("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3},[%4];"
                : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                : "l"(m.weights + fragment * 128 + lane * 4));
            const uint *x = act + (p % P) * words_per_input + 8 * k + q;
            uint ws = m.scales[fragment * 16 + p * 2 + (lane & 1)];
            uint xs = reinterpret_cast<uint *>(sf)[(p % P) * (max_columns / 64) + k];
            asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32."
                         "e2m1.e2m1.f32.ue4m3 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x[0]), "r"(x[4]), "r"(ws), "r"(xs));
        }
        if (2 * q < P) {
            const uint i = (warp * 16 + lane / 4) * P + 2 * q;
            partial[i] = c0;
            partial[i + 8 * P] = c2;
            if (2 * q + 1 < P) {
                partial[i + 1] = c1;
                partial[i + 8 * P + 1] = c3;
            }
        }
        __syncthreads();
        if (tid < 16 * P) {
            float value = 0;
            for (uint w = 0; w < 32; ++w)
                value += partial[w * 16 * P + tid];
            value *= m.alpha;
            uint i = (tid % P) * output_stride + 16 * tile + tid / P;
            if (multiply_gate)
                value *= gelu(output[i]);
            if (role == 10)
                ordered[(tid % P) * 16 + tid / P] = value;
            else
                output[i] = value;
            if (mirror_offset)
                output[i + mirror_offset] = value;
        }
        __syncthreads();
        if (role == 10) {
            if (tid < 16 * P)
                emit(ordered[tid], down_input_scale, buffer(workspace, mlp_result), tid / 16,
                     tile * 16 + tid % 16);
            __syncthreads();
        }
    }
}

struct HeadScores {
    float v[P];
    __device__ float operator[](uint p) const { return v[p]; }
};
__device__ HeadScores head(const T *table, uint row, const float *input, uint lane) {
    HeadScores sum{};
    const T *weights = table + (ulong)row * kW;
    for (uint i = lane; i < kW; i += 32) {
        float w = float(weights[i]);
#pragma unroll
        for (uint p = 0; p < P; ++p)
            sum.v[p] = fmaf(w, input[p * kSlot + i], sum.v[p]);
    }
#pragma unroll
    for (uint p = 0; p < P; ++p)
        sum.v[p] = warp_sum(sum.v[p]);
    return sum;
}
} // namespace nvfp4
