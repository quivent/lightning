#include <cuda_runtime.h>

namespace {
constexpr int heads = 48, width = 128, key_heads = 16, slots = 3;
constexpr int warp = 32, threads = 256;

__device__ float sum_warp(float value) {
    for (int offset = warp / 2; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return __shfl_sync(0xffffffff, value, 0);
}

// A warp keeps one value column's 128 state entries in registers. Slots one
// and two can be siblings or a chain. Only their rank-one corrections survive.
__global__ void evaluate(const float *state, const float *q, const float *k, const float *v,
                         const float *decay, const float *beta, bool chain, float *deltas, float *out) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warp, column = tid / warp;
    const int head = column / width;
    float root[width / warp], current[width / warp];
#pragma unroll
    for (int i = 0; i < width / warp; ++i)
        current[i] = state[column * width + i * warp + lane];
#pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        int key_row = (slot * key_heads + head / (heads / key_heads)) * width;
        int value_index = slot * heads * width + column;
        float memory = 0.0f;
#pragma unroll
        for (int i = 0; i < width / warp; ++i) {
            if (slot == 2 && !chain)
                current[i] = root[i];
            current[i] *= decay[slot * heads + head];
            memory += current[i] * k[key_row + i * warp + lane];
        }
        const float delta = (v[value_index] - sum_warp(memory)) * beta[slot * heads + head];
        float answer = 0.0f;
#pragma unroll
        for (int i = 0; i < width / warp; ++i) {
            current[i] += k[key_row + i * warp + lane] * delta;
            if (slot == 0)
                root[i] = current[i];
            answer += current[i] * q[key_row + i * warp + lane];
        }
        answer = sum_warp(answer);
        if (lane == 0) {
            out[value_index] = answer;
            deltas[value_index] = delta;
        }
    }
}

// After the vocabulary check, apply the root and its accepted descendants.
__global__ void commit(float *state, const float *k, const float *decay, const float *deltas, bool chain,
                       int last) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = index / width, head = column / width;
    float x = state[index];
    for (int slot = 0; slot <= last; ++slot) {
        if (!chain && last == 2 && slot == 1)
            continue;
        const int key_row = (slot * key_heads + head / (heads / key_heads)) * width;
        x = x * decay[slot * heads + head] +
            k[key_row + index % width] * deltas[slot * heads * width + column];
    }
    state[index] = x;
}
} // namespace

extern "C" int evaluate_slots(const float *state, const float *q, const float *k, const float *v,
                              const float *decay, const float *beta, int chain, float *deltas, float *out,
                              cudaStream_t stream) {
    evaluate<<<heads * width * warp / threads, threads, 0, stream>>>(state, q, k, v, decay, beta, chain,
                                                                     deltas, out);
    return cudaGetLastError();
}

extern "C" int commit_slots(float *state, const float *k, const float *decay, const float *deltas, int chain,
                            int last, cudaStream_t stream) {
    if (last < 0 || last >= slots)
        return cudaErrorInvalidValue;
    commit<<<heads * width * width / threads, threads, 0, stream>>>(state, k, decay, deltas, chain, last);
    return cudaGetLastError();
}

namespace {
constexpr int channels = 2 * key_heads * width + heads * width;

// Each channel has three committed samples. The depth-four convolution
// picks its history from the appropriate branch before applying SiLU.
__global__ void convolve(const float *history, const float *input, const float *weights, bool chain,
                         float *output) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float h0 = history[c], h1 = history[channels + c], h2 = history[2 * channels + c];
    float x0 = input[c], x1 = input[channels + c], x2 = input[2 * channels + c];
    for (int slot = 0; slot < slots; ++slot) {
        const float x = slot == 0 ? x0 : (slot == 1 ? x1 : x2);
        const float *w = weights + 4 * c;
        float sum = h0 * w[0] + h1 * w[1] + h2 * w[2] + x * w[3];
        output[slot * channels + c] = sum / (1.0f + expf(-sum));
        if (slot == 0 || chain) {
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
    }
}

__global__ void commit_history(float *history, const float *input, bool chain, int last) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float a = history[c], b = history[channels + c], d = history[2 * channels + c];
    for (int slot = 0; slot <= last; ++slot) {
        if (!chain && last == 2 && slot == 1)
            continue;
        a = b;
        b = d;
        d = input[slot * channels + c];
    }
    history[c] = a;
    history[channels + c] = b;
    history[2 * channels + c] = d;
}
} // namespace

extern "C" int convolve_slots(const float *history, const float *input, const float *weights, int chain,
                              float *output, cudaStream_t stream) {
    convolve<<<channels / threads, threads, 0, stream>>>(history, input, weights, chain, output);
    return cudaGetLastError();
}

extern "C" int commit_convolution(float *history, const float *input, int chain, int last,
                                  cudaStream_t stream) {
    if (last < 0 || last >= slots)
        return cudaErrorInvalidValue;
    commit_history<<<channels / threads, threads, 0, stream>>>(history, input, chain, last);
    return cudaGetLastError();
}
