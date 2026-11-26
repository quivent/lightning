#pragma once
#include "format.cuh"

__device__ inline Scores three_bit_project(const uint *packed, const ulong *d, const uint *scale_bits,
                                           const uint *exceptions, uint row, const float *inputs,
                                           uint columns, uint lane, uint stride) {
    const uint groups = columns / 128;
    const uint *words = packed + d[0] + (ulong)row * groups * 12;
    const ulong offset = d[1] + (ulong)row * groups;
    const __half *scales = reinterpret_cast<const __half *>(scale_bits) + offset;
    const uint *outliers = exceptions + offset;
    Scores sums{};
    for (uint group = 0; group < groups; ++group) {
        __half scale = scales[group];
        uint exception = outliers[group];
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint i = group * 128 + j * 32 + lane;
            float w = q3::decode(words + group * 12, scale, exception, j * 32 + lane);
            accumulate(sums, w, inputs[i], inputs[stride + i], inputs[2 * stride + i]);
        }
    }
    return {warp_sum(sums.x), warp_sum(sums.y), warp_sum(sums.z)};
}
