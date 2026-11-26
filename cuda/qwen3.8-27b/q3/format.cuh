#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q3 {
constexpr unsigned block_size = 128;
__device__ __forceinline__ float magnitude(unsigned code) {
    return (code & 2) ? ((code & 1) ? 2.152f : 1.3439f) : ((code & 1) ? 0.756f : 0.2451f);
}
__device__ __forceinline__ unsigned nearest(float normalized) {
    return (normalized > 0.50055f) + (normalized > 1.04995f) + (normalized > 1.74795f);
}
__device__ __forceinline__ float decode(const unsigned *words, __half scale, unsigned exception,
                                        unsigned offset) {
    if ((exception & 127u) == offset)
        return __uint_as_float(exception & 0xffff0000u);
    const unsigned lane = offset & 31u;
    words += 3u * (offset / 32u);
    const unsigned code = ((words[0] >> lane) & 1u) | (((words[1] >> lane) & 1u) << 1);
    float value = magnitude(code) * __half2float(scale);
    return ((words[2] >> lane) & 1u) ? -value : value;
}
} // namespace q3
