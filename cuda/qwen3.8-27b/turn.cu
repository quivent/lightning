#include "../gemma4-e2b/packed_dot.cuh"
#ifdef QWEN_THREE_BIT
#include "q3/project.cuh"
#endif
#include <cuda/atomic>
#include <cuda_bf16.h>

namespace {
using BFloat = __nv_bfloat16;
constexpr uint hidden = 5120, ff = 17408, vocab = 248320, slots = 3, cap = 2050, stride = 17408;
constexpr uint columns = 10240, value_width = 6144, heads = 48, width = 128,
               value_cells = heads * width * width;
constexpr uint matrix_roles = 10, small_roles = 9;
enum Matrix { Gate, Up, Down, QKV, Z, Beta, Alpha, Out, K, V };
enum Vector { InputNorm, PostNorm, Conv, DeltaBias, LogA, GatedNorm, QNorm, KNorm, Unused };
__device__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ void sync_grid(uint *counter, uint goal) {
    __syncthreads();
    if (!threadIdx.x) {
        cuda::atomic_ref<uint, cuda::thread_scope_device> a(*counter);
        a.fetch_add(1, cuda::memory_order_acq_rel);
        while (a.load(cuda::memory_order_acquire) < goal) {
        }
    }
    __syncthreads();
}
__device__ void norm(const float *x, float *y, const BFloat *weight, float *red, uint tid) {
    for (uint p = 0; p < slots; ++p) {
        float sum = 0;
        for (uint i = tid; i < hidden; i += 1024) {
            float v = x[p * hidden + i];
            sum = fmaf(v, v, sum);
        }
        sum = warp_sum(sum);
        if (!(tid % 32))
            red[p * 32 + tid / 32] = sum;
    }
    __syncthreads();
    for (uint p = 0; p < slots; ++p) {
        float scale = rsqrtf(warp_sum(red[p * 32 + tid % 32]) / hidden + 1e-6f);
        for (uint i = tid; i < hidden; i += 1024)
            y[p * hidden + i] = x[p * hidden + i] * scale * (1.0f + float(weight[i]));
    }
    __syncthreads();
}

__device__ uint propose(const uint *history, uint pos, const uint *bank, const uint *single) {
    constexpr uint mask = (1u << 23) - 1;
    for (uint k = 3; k >= 1; --k) {
        if (pos + 1 < k)
            continue;
        for (int i = int(pos) - int(k); i >= 0; --i) {
            bool same = true;
            for (uint j = 0; j < k; ++j)
                same &= history[i + j] == history[pos + 1 - k + j];
            if (same)
                return history[i + k];
        }
        if (k == 1)
            break;
        uint a = history[pos + 1 - k], b = history[pos + 2 - k], c = k == 3 ? history[pos] : 0;
        uint h = (a * 0x9e3779b1u) ^ (b * 0x85ebca6bu);
        uint tag = a * 0x165667b1u + b * 0xd3a2646cu + k;
        if (k == 3) {
            h ^= (c * 0xc2b2ae35u) ^ 0x27d4eb2fu;
            tag += c * 0xfd7046c5u;
        }
        for (uint j = 0; j < 32; ++j) {
            const uint *row = bank + 4 * ((h + j) & mask);
            if (row[0] == 0xffffffffu)
                break;
            if (row[0] == (tag >> 18))
                return row[1];
        }
    }
    return single[4 * history[pos]];
}

__device__ float embed(const uint *pack, const ulong *d, const uint *offsets, const uint *entries, uint token,
                       uint i) {
#ifdef QWEN_THREE_BIT
    ulong group = (ulong)token * (hidden / 128) + i / 128, meta = d[1] + group;
    return q3::decode(pack + d[0] + group * 12, reinterpret_cast<const __half *>(offsets)[meta],
                      entries[meta], i % 128);
#else
    const uint *row = pack + d[0] + (ulong)token * (hidden / 8) * 3 + (i / 8) * 3;
    uint bit = i % 8 * 12, word = bit / 32, shift = bit % 32;
    uint v = row[word] >> shift;
    if (shift > 20)
        v |= row[word + 1] << (32 - shift);
    float x = expand_weight(v & 4095, d[2]);
    for (uint j = offsets[d[1] + token]; j < offsets[d[1] + token + 1]; ++j)
        if ((entries[j] & 65535) == i)
            return __uint_as_float(entries[j] & 0xffff0000u);
    return x;
#endif
}

__global__ __launch_bounds__(1024) void turn(const ulong *bindings, const uint *ids, uint length, uint count,
                                             uint guessing, uint *output, uint *stats) {
    const uint *pk = (uint *)bindings[0], *xr = (uint *)bindings[1], *xe = (uint *)bindings[2];
    const ulong *desc = (ulong *)bindings[3], *small_desc = (ulong *)bindings[4];
    const BFloat *small = (BFloat *)bindings[5];
    const uint tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = blockIdx.x, G = gridDim.x,
               s = g * 32 + warp, S = G * 32;
    float *x = (float *)bindings[6] + g * 2 * slots * hidden, *h = x + slots * hidden;
    float *a = (float *)bindings[7], *b = a + slots * stride, *down = b + slots * stride;
    float *state = (float *)bindings[8], *conv_history = (float *)bindings[9], *kv = (float *)bindings[10];
    uint *hist = (uint *)bindings[11] + g * (cap + 4);
    const uint *bank = (uint *)bindings[12], *single = (uint *)bindings[13];
    __shared__ float red[3 * 32], scores[cap];
    __shared__ uint local_id[3 * 32], tokens[3], advance;
    uint generation = 0, pos = 0, active = 0, end = length + count - 1;
#define WAIT() sync_grid(stats + 7, ++generation * G)
#define ROWS(r, n) for (uint r = s, r##_end = (n); r < r##_end; r += S)
    if (!tid) {
        for (uint p = 0; p < 3; ++p) {
            tokens[p] = p < length ? ids[p] : propose(hist, p - 1, bank, single);
            hist[p] = tokens[p];
        }
    }
    __syncthreads();
    auto target_head = [&](uint r) {
#ifdef QWEN_THREE_BIT
        return three_bit_project(pk, desc + 641 * 3, xr, xe, r, h, hidden, lane, hidden);
#else
        return dot_one(packed_row(pk, desc, xr, 641, r, hidden), xe, r, h, hidden, lane, hidden);
#endif
    };
    while (pos < end) {
        for (uint p = 0; p < 3; ++p)
            for (uint i = tid; i < hidden; i += 1024)
                x[p * hidden + i] = embed(pk, desc + 3 * 640, xr, xe, tokens[p], i);
        __syncthreads();
        auto run_layer = [&](uint l, uint pos, bool draft) {
            const bool full = draft || (l % 4) == 3;
            const uint lin = l - l / 4, att = draft ? 16 : l / 4;
            const ulong *sd = small_desc + l * small_roles;
#ifdef QWEN_NATIVE_MTP
            if (draft)
                sd = (const ulong *)bindings[18];
#endif
            auto sw = [&](uint role) {
                return
#ifdef QWEN_NATIVE_MTP
                    (draft ? (const BFloat *)bindings[19] : small)
#else
                    small
#endif
                    + sd[role];
            };
            auto row = [&](uint role, uint r, uint n) {
#ifdef QWEN_NATIVE_MTP
                if (draft)
                    return packed_row((const uint *)bindings[14], (const ulong *)bindings[17],
                                      (const uint *)bindings[15], role, r, n);
#endif
                return packed_row(pk, desc, xr, l * matrix_roles + role, r, n);
            };
            const uint *entries = xe;
#ifdef QWEN_NATIVE_MTP
            if (draft)
                entries = (const uint *)bindings[16];
#endif
            auto project = [&](uint role, uint r, const float *in, uint n, uint step) {
#ifdef QWEN_THREE_BIT
                if (!draft)
                    return three_bit_project(pk, desc + 3 * (l * matrix_roles + role), xr, xe, r, in, n, lane,
                                             step);
#endif
                return dot_one(row(role, r, n), entries, r, in, n, lane, step);
            };
            auto put = [&](float *out, uint at, Scores v) {
                if (!lane)
                    for (uint p = 0; p < 3; ++p)
                        out[p * stride + at] = v[p];
            };
            norm(x, h, sw(InputNorm), red, tid);
            if (!full) {
                ROWS(r, columns) put(a, r, project(QKV, r, h, hidden, hidden));
                ROWS(r, value_width) put(a, columns + r, project(Z, r, h, hidden, hidden));
                ROWS(r, heads) {
                    Scores beta = project(Beta, r, h, hidden, hidden),
                           alpha = project(Alpha, r, h, hidden, hidden);
                    if (!lane)
                        for (uint p = 0; p < 3; ++p) {
                            float v = alpha[p] + float(sw(DeltaBias)[r]);
                            a[p * stride + 16384 + r] = 1.0f / (1.0f + expf(-beta[p]));
                            a[p * stride + 16432 + r] =
                                expf(-expf(float(sw(LogA)[r])) * (fmaxf(v, 0) + log1pf(expf(-fabsf(v)))));
                        }
                }
                WAIT();
                for (uint i = g * 1024 + tid; i < columns; i += G * 1024) {
                    const float *base = conv_history + ((active * 48 + lin) * 3) * columns;
                    float h0 = pos ? base[i] : 0, h1 = pos ? base[columns + i] : 0,
                          h2 = pos ? base[2 * columns + i] : 0;
                    const BFloat *w = sw(Conv) + 4 * i;
                    for (uint p = 0; p < 3; ++p) {
                        float v = a[p * stride + i];
                        b[p * stride + i] =
                            silu(h0 * float(w[0]) + h1 * float(w[1]) + h2 * float(w[2]) + v * float(w[3]));
                        float *next = conv_history + ((((active + p + 1) % 4) * 48 + lin) * 3) * columns;
                        next[i] = h1;
                        next[columns + i] = h2;
                        next[2 * columns + i] = v;
                        h0 = h1;
                        h1 = h2;
                        h2 = v;
                    }
                }
                WAIT();
                ROWS(job, 3u * 32u) {
                    uint p = job / 32, j = job % 32;
                    float *v = b + p * stride + j * width;
                    float ss = 0;
                    for (uint i = lane; i < width; i += 32)
                        ss = fmaf(v[i], v[i], ss);
                    float scale = rsqrtf(warp_sum(ss) + 1e-6f) * (j < 16 ? 0.0883883476483f : 1.0f);
                    for (uint i = lane; i < width; i += 32)
                        v[i] *= scale;
                }
                WAIT();
                ROWS(col, value_width) {
                    const uint head = col / width;
                    float st[4];
                    for (uint j = 0; j < 4; ++j)
                        st[j] = pos ? state[((active * 48 + lin) * value_width + col) * width + j * 32 + lane]
                                    : 0;
                    for (uint p = 0; p < 3; ++p) {
                        const float *q = b + p * stride + (head / 3) * width, *k = q + 2048;
                        float mem = 0, decay = a[p * stride + 16432 + head];
                        for (uint j = 0; j < 4; ++j) {
                            st[j] *= decay;
                            mem = fmaf(st[j], k[j * 32 + lane], mem);
                        }
                        float delta =
                                  (b[p * stride + 4096 + col] - warp_sum(mem)) * a[p * stride + 16384 + head],
                              answer = 0;
                        float *dst = state + (((active + p + 1) % 4) * 48 + lin) * value_cells + col * width;
                        for (uint j = 0; j < 4; ++j) {
                            st[j] = fmaf(k[j * 32 + lane], delta, st[j]);
                            dst[j * 32 + lane] = st[j];
                            answer = fmaf(st[j], q[j * 32 + lane], answer);
                        }
                        answer = warp_sum(answer);
                        if (!lane)
                            a[p * stride + col] = answer;
                    }
                }
                WAIT();
                ROWS(job, 3u * heads) {
                    uint p = job / heads, j = job % heads;
                    float *v = a + p * stride + j * width;
                    float ss = 0;
                    for (uint i = lane; i < width; i += 32)
                        ss = fmaf(v[i], v[i], ss);
                    float scale = rsqrtf(warp_sum(ss) / width + 1e-6f);
                    for (uint i = lane; i < width; i += 32)
                        b[p * stride + j * width + i] =
                            v[i] * scale * float(sw(GatedNorm)[i]) * silu(v[columns + i]);
                }
            } else {
                ROWS(r, 12288u) put(a, r, project(QKV, r, h, hidden, hidden));
                ROWS(r, 1024u) {
                    put(a, 12288 + r, project(K, r, h, hidden, hidden));
                    put(a, 13312 + r, project(V, r, h, hidden, hidden));
                }
                WAIT();
                ROWS(job, 3u * 28u) {
                    uint p = job / 28, j = job % 28;
                    bool key = j >= 24;
                    uint head = key ? j - 24 : j;
                    const float *v = a + p * stride + (key ? 12288 + head * 256 : head * 512);
                    float ss = 0;
                    for (uint i = lane; i < 256; i += 32)
                        ss = fmaf(v[i], v[i], ss);
                    float scale = rsqrtf(warp_sum(ss) / 256 + 1e-6f);
                    const BFloat *n = sw(key ? KNorm : QNorm);
                    float *dst = key ? kv + ((att * 2 * cap + pos + p) * 1024 + head * 256)
                                     : b + p * stride + head * 256;
                    for (uint i = lane; i < 256; i += 32) {
                        float v0 = v[i] * scale * (1 + float(n[i]));
                        if (i < 64) {
                            uint k = i % 32, other = i ^ 32;
                            float sn, cs;
                            sincosf((pos + p) * powf(1e7f, -2.0f * k / 64.0f), &sn, &cs);
                            v0 = v0 * cs + (i < 32 ? -sn : sn) * v[other] * scale * (1 + float(n[other]));
                        }
                        dst[i] = v0;
                        if (key)
                            dst[cap * 1024 + i] = a[p * stride + 13312 + head * 256 + i];
                    }
                }
                WAIT();
                for (uint job = g; job < 3 * 24; job += G) {
                    uint p = job / 24, head = job % 24;
                    const float *q = b + p * stride + head * 256;
                    const float *k = kv + att * 2 * cap * 1024 + (head / 6) * 256;
                    for (uint t = warp; t <= pos + p; t += 32) {
                        float dot = 0;
                        for (uint i = lane; i < 256; i += 32)
                            dot = fmaf(q[i], k[t * 1024 + i], dot);
                        dot = warp_sum(dot);
                        if (!lane)
                            scores[t] = dot * 0.0625f;
                    }
                    __syncthreads();
                    float high = -INFINITY;
                    for (uint t = tid; t <= pos + p; t += 1024)
                        high = fmaxf(high, scores[t]);
                    for (uint d = 16; d; d /= 2)
                        high = fmaxf(high, __shfl_xor_sync(~0u, high, d));
                    if (!lane)
                        red[warp] = high;
                    __syncthreads();
                    high = red[lane];
                    for (uint d = 16; d; d /= 2)
                        high = fmaxf(high, __shfl_xor_sync(~0u, high, d));
                    __syncthreads();
                    float total = 0;
                    for (uint t = tid; t <= pos + p; t += 1024) {
                        float z = expf(scores[t] - high);
                        scores[t] = z;
                        total += z;
                    }
                    total = warp_sum(total);
                    if (!lane)
                        red[warp] = total;
                    __syncthreads();
                    total = warp_sum(red[lane]);
                    if (tid < 256) {
                        float val = 0;
                        for (uint t = 0; t <= pos + p; ++t)
                            val = fmaf(scores[t], k[(cap + t) * 1024 + tid], val);
                        float gate = a[p * stride + head * 512 + 256 + tid];
                        b[p * stride + head * 256 + tid] = val / total / (1.0f + expf(-gate));
                    }
                    __syncthreads();
                }
            }
            WAIT();
            ROWS(r, hidden) put(a, r, project(Out, r, b, 6144, stride));
            WAIT();
            for (uint p = 0; p < 3; ++p)
                for (uint i = tid; i < hidden; i += 1024)
                    x[p * hidden + i] += a[p * stride + i];
            __syncthreads();
            norm(x, h, sw(PostNorm), red, tid);
            ROWS(r, ff) {
                Scores vals[2]{};
#ifdef QWEN_THREE_BIT
                if (!draft) {
                    vals[0] = project(Gate, r, h, hidden, hidden);
                    vals[1] = project(Up, r, h, hidden, hidden);
                } else
#endif
                {
                    PackedRow tables[] = {row(Gate, r, hidden), row(Up, r, hidden)};
                    dot_rows(tables, entries, r, h, hidden, lane, hidden, vals);
                }
                if (!lane)
                    for (uint p = 0; p < 3; ++p)
                        b[p * stride + r] = silu(vals[0][p]) * vals[1][p];
            }
            WAIT();
            ROWS(r, hidden) put(down, r, project(Down, r, b, ff, stride));
            WAIT();
            for (uint p = 0; p < 3; ++p)
                for (uint i = tid; i < hidden; i += 1024)
                    x[p * hidden + i] += down[p * stride + i];
            __syncthreads();
        };
        for (uint l = 0; l < 64; ++l)
            run_layer(l, pos, false);
        if (pos + 3 >= length) {
            norm(x, h, small + small_desc[64 * small_roles], red, tid);
            float best[3] = {-INFINITY, -INFINITY, -INFINITY};
            uint ids_best[3] = {};
            ROWS(r, vocab) {
                auto t = target_head(r);
                for (uint p = 0; p < 3; ++p)
                    if (t[p] > best[p]) {
                        best[p] = t[p];
                        ids_best[p] = r;
                    }
            }
            if (!lane)
                for (uint p = 0; p < 3; ++p) {
                    red[p * 32 + warp] = best[p];
                    local_id[p * 32 + warp] = ids_best[p];
                }
            __syncthreads();
            if (!tid)
                for (uint p = 0; p < 3; ++p) {
                    uint bi = p * 32;
                    for (uint j = bi + 1; j < (p + 1) * 32; ++j)
                        if (red[j] > red[bi] || (red[j] == red[bi] && local_id[j] < local_id[bi]))
                            bi = j;
                    b[p * 2 * G + g] = red[bi];
                    b[p * 2 * G + G + g] = __uint_as_float(local_id[bi]);
                }
        }
        WAIT();
        if (!tid) {
            uint n = 0, next = 0;
            for (uint p = 0; p < 3 && pos + p < end; ++p) {
                if (p && (!guessing || next != tokens[p]))
                    break;
                uint id;
                if (pos + p + 1 < length)
                    id = ids[pos + p + 1];
                else {
                    uint bi = 0;
                    for (uint j = 1; j < G; ++j)
                        if (b[p * 2 * G + j] > b[p * 2 * G + bi] ||
                            (b[p * 2 * G + j] == b[p * 2 * G + bi] &&
                             __float_as_uint(b[p * 2 * G + G + j]) < __float_as_uint(b[p * 2 * G + G + bi])))
                            bi = j;
                    id = __float_as_uint(b[p * 2 * G + G + bi]);
                    if (!g)
                        output[pos + p + 1 - length] = id;
                }
                next = id;
                hist[pos + p + 1] = id;
                ++n;
            }
            advance = n;
            tokens[0] = next;
            if (!g) {
                ++stats[0];
                stats[1] += n - 1;
            }
            for (uint p = 1; p < 3; ++p) {
                uint j = pos + n + p;
                tokens[p] = j < length ? ids[j] : propose(hist, j - 1, bank, single);
                hist[j] = tokens[p];
            }
        }
        __syncthreads();
#ifdef QWEN_NATIVE_MTP
        if (guessing && pos + advance < end) {
#include "mtp_step.cuh"
        }
#endif
        pos += advance;
        active = (active + advance) % 4;
    }
#undef ROWS
#undef WAIT
}
} // namespace
extern "C" int run_turn(const ulong *bindings, const uint *ids, uint length, uint count, uint guessing,
                        uint *output, uint *stats, uint groups, cudaStream_t stream) {
    if (!length || !count || length + count - 1 > 2048)
        return cudaErrorInvalidValue;
    void *args[] = {&bindings, &ids, &length, &count, &guessing, &output, &stats};
    return cudaLaunchCooperativeKernel((void *)turn, groups, 1024, args, 0, stream);
}
