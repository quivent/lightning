#include "format.cuh"
namespace {
__device__ float sum(float x) {
    for (int d = 16; d; d /= 2)
        x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__global__ void encode(const unsigned short *src, unsigned *words, __half *scales, unsigned *exceptions,
                       unsigned groups) {
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x, g = tid / 32, lane = tid % 32;
    if (g >= groups)
        return;
    float x[4], high = -1;
    unsigned ix = 0;
    for (unsigned j = 0; j < 4; ++j) {
        x[j] = __uint_as_float(unsigned(src[g * 128 + j * 32 + lane]) << 16);
        float v = fabsf(x[j]);
        if (v > high) {
            high = v;
            ix = j * 32 + lane;
        }
    }
    for (int d = 16; d; d /= 2) {
        float v = __shfl_xor_sync(~0u, high, d);
        unsigned i = __shfl_xor_sync(~0u, ix, d);
        if (v > high || (v == high && i < ix)) {
            high = v;
            ix = i;
        }
    }
    float energy = 0;
    for (unsigned j = 0; j < 4; ++j)
        if (j * 32 + lane != ix)
            energy = fmaf(x[j], x[j], energy);
    float scale = sqrtf(sum(energy) / 127.0f);
    for (unsigned iter = 0; iter < 4; ++iter) {
        float num = 0, den = 0;
        for (unsigned j = 0; j < 4; ++j)
            if (j * 32 + lane != ix) {
                float v = fabsf(x[j]), c = q3::magnitude(q3::nearest(scale > 0 ? v / scale : 0.0f));
                num = fmaf(v, c, num);
                den = fmaf(c, c, den);
            }
        scale = sum(num) / sum(den);
    }
    const __half stored = __float2half_rn(scale);
    scale = __half2float(stored);
    if (!lane) {
        scales[g] = stored;
        exceptions[g] = (unsigned(src[g * 128 + ix]) << 16) | ix;
    }
    for (unsigned j = 0; j < 4; ++j) {
        unsigned code = q3::nearest(scale > 0 ? fabsf(x[j]) / scale : 0.0f);
        unsigned lo = __ballot_sync(~0u, code & 1), hi = __ballot_sync(~0u, code & 2);
        unsigned sign = __ballot_sync(~0u, signbit(x[j]));
        if (!lane) {
            words[g * 12 + j * 3] = lo;
            words[g * 12 + j * 3 + 1] = hi;
            words[g * 12 + j * 3 + 2] = sign;
        }
    }
}
} // namespace
extern "C" int encode_groups(const unsigned short *src, unsigned *words, __half *scales, unsigned *exceptions,
                             unsigned groups, cudaStream_t stream) {
    encode<<<(groups + 7) / 8, 256, 0, stream>>>(src, words, scales, exceptions, groups);
    return cudaGetLastError();
}
