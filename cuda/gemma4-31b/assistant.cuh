// Four-layer Gemma assistant. All projections use BF16 checkpoint values with FP32 accumulation.
__device__ inline float draft_dot(const T *weights, const float *input, uint columns, uint lane) {
    float sum = 0;
    for (uint i = lane; i < columns; i += 32)
        sum = fmaf(float(weights[i]), input[i], sum);
    return warp_sum(sum);
}

__device__ inline float draft_rms(float x, float *reduce, uint tid) {
    float sum = warp_sum(x * x);
    if (tid % 32 == 0)
        reduce[tid / 32] = sum;
    __syncthreads();
    sum = warp_sum(reduce[tid % 32]);
    __syncthreads();
    return rsqrtf(sum / 1024.0f + 1e-6f);
}

// One CTA owns one query head and attends to the target's verified KV prefix.
__device__ inline void draft_attention(const float *q, const T *norm, const uint *keys, const uint *values,
                                       float *out, uint head, uint width, uint position, bool global,
                                       uint tid, float *query, float *scores, float *reduce) {
    uint lane = tid % 32, warp = tid / 32;
    float x = tid < width ? q[head * width + tid] : 0;
    float sum = warp_sum(x * x);
    if (!lane)
        reduce[warp] = sum;
    __syncthreads();
    float scale = rsqrtf(warp_sum(reduce[lane]) / float(width) + 1e-6f);
    if (tid < width)
        query[tid] = x * scale * float(norm[tid]);
    __syncthreads();
    uint half_width = width / 2;
    if (tid < (global ? width / 8 : half_width)) {
        float sn, cs;
        sincosf(position * powf(global ? 1.0e6f : 1.0e4f, -2.0f * tid / width), &sn, &cs);
        float a = query[tid], b = query[tid + half_width];
        query[tid] = a * cs - b * sn;
        query[tid + half_width] = b * cs + a * sn;
    }
    __syncthreads();
    uint begin = global || position <= 1024 ? 0 : position - 1024;
    uint first = ((global ? 59u : 58u) * 2048u + begin) * 4096u + head / (global ? 8u : 2u) * width;
    for (uint t = warp; t < position - begin; t += 32) {
        float dot = 0;
        for (uint i = lane; i < width; i += 32)
            dot = fmaf(query[i], __uint_as_float(keys[first + t * 4096u + i]), dot);
        dot = warp_sum(dot);
        if (!lane)
            scores[t] = dot;
    }
    __syncthreads();
    float high = -INFINITY;
    for (uint t = tid; t < position - begin; t += 1024)
        high = fmaxf(high, scores[t]);
    for (uint d = 16; d; d /= 2)
        high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, d));
    if (!lane)
        reduce[warp] = high;
    __syncthreads();
    high = reduce[lane];
    for (uint d = 16; d; d /= 2)
        high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, d));
    __syncthreads();
    float total = 0;
    for (uint t = tid; t < position - begin; t += 1024) {
        float v = expf(scores[t] - high);
        scores[t] = v;
        total += v;
    }
    total = warp_sum(total);
    if (!lane)
        reduce[warp] = total;
    __syncthreads();
    total = warp_sum(reduce[lane]);
    if (tid < width) {
        float v = 0;
        for (uint t = 0; t < position - begin; ++t)
            v = fmaf(scores[t], __uint_as_float(values[first + t * 4096u + tid]), v);
        out[head * width + tid] = v / total;
    }
}
