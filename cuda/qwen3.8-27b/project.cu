#include "../gemma4-e2b/packed_dot.cuh"

namespace {
__global__ void project(const uint3 *weights, const uint *row_offsets, const uint *exceptions, uint base,
                        uint rows, uint columns, const float *inputs, float *output) {
    const uint thread = blockIdx.x * blockDim.x + threadIdx.x;
    const uint r = thread / 32u, lane = thread % 32u;
    if (r >= rows)
        return;
    PackedRow row{weights + static_cast<unsigned long long>(r) * (columns / 8u), row_offsets, base};
    Scores result = dot_one(row, exceptions, r, inputs, columns, lane, columns);
    if (!lane) {
        for (uint p = 0; p < 3; ++p)
            output[p * rows + r] = result[p];
    }
}
} // namespace

extern "C" int project_slots(const uint3 *weights, const uint *row_offsets, const uint *exceptions, uint base,
                             uint rows, uint columns, const float *inputs, float *output,
                             cudaStream_t stream) {
    if (columns % 8 || !rows)
        return cudaErrorInvalidValue;
    project<<<(rows + 7) / 8, 256, 0, stream>>>(weights, row_offsets, exceptions, base, rows, columns, inputs,
                                                output);
    return cudaGetLastError();
}
