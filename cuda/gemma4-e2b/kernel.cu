// CUDA target trial for the Gemma 4 E2B score, derived from Sayer's stage-8
// gemma4_e2b_spec.metal. One cooperative grid owns the full turn.
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>
using T = __nv_bfloat16;
#include "packed_dot.cuh"
#if defined(LIGHTNING_THIRD_ASSISTANT) && !defined(LIGHTNING_FOUR_SLOT)
#error "The third assistant proposal requires four verifier slots"
#endif
#if defined(LIGHTNING_FIFTH_SLOT) && (!defined(LIGHTNING_FOUR_SLOT) || !defined(LIGHTNING_THIRD_ASSISTANT))
#error "The fifth verifier position extends a three-assistant linear chain"
#endif
#if defined(LIGHTNING_FOURTH_ASSISTANT) && !defined(LIGHTNING_FIFTH_SLOT)
#error "Four assistant proposals require five verifier positions"
#endif
#ifdef LIGHTNING_FOUR_SLOT
#if !defined(LIGHTNING_GEMMA_31B) || !defined(LIGHTNING_GEMMA_NVFP4) || !defined(LIGHTNING_GEMMA_ASSISTANT)
#error "Four verifier slots require the Gemma 31B NVFP4 target and assistant"
#endif
#ifdef LIGHTNING_FIFTH_SLOT
constexpr uint P = 5;
#else
constexpr uint P = 4;
#endif
#else
constexpr uint P = 3;
#endif
constexpr uint kNS = P; // slots the places are laid out for
// where a slot stands, counted from the true position: a guessed slot one on; the following slot (cs, when
// there is one this pass) two on, behind slot 1's guess
#define OFF(p) (P >= 4 ? (p) : ((p) == 0u ? 0u : ((p) == cs ? 2u : 1u)))

#ifdef LIGHTNING_GEMMA_31B
constexpr uint kLayers = 60u, kW = 5376u, kVocab = 262144u, kWindow = 1024u, kQH = 32u;
constexpr uint kMaxPos = 2048u, kThreads = 1024u, kSG = 32u, kKvLayers = kLayers, kKW = 512u;
constexpr uint kCacheWidth = 4096u, kEmbeddingTable = 1020u;
constexpr float kEps = 1e-6f, kSqrtW = 73.32121111929344f;
constexpr uint oX = 0u, oH = kW, oPART = 2 * kW, kSlot = oPART + kSG * kKW;
constexpr uint oA = kSlot + 1, oACT = kSlot + 2, oGT = kSlot + 3;
constexpr uint kBundle = kNS * kSlot, kAsidePlane = kLayers * kNS * kCacheWidth;
constexpr uint EXS = 21504u, kHalf = kNS * EXS, EBEST = 2 * kHalf;
#else
constexpr uint kLayers = 35u, kW = 1536u, kVocab = 262144u, kPW = 256u, kWindow = 512u, kQH = 8u;
constexpr uint kMaxPos = 2048, kThreads = 1024u, kSG = 32u, kKvLayers = 15u, kKW = 512u;
constexpr float kEps = 1e-6f, kSqrtW = 39.191835884530846f, kInvSqrtW = 0.025515518153991442f;
constexpr uint kPLI = kLayers * kPW; // 8960
// one slot's working places (floats); a bundle holds P of them kSlot apart, then the K and V kept aside
constexpr uint oX = 0u, oH = 1536u, oA = 8192u, oACT = 13824u, oPLI = 26112u, oGT = 35072u, oPART = 35328u;
constexpr uint kSlot = 53248; // Float stride retained from the stage-8 scratch layout.
constexpr uint oAside = kNS * kSlot;
constexpr uint kAsidePlane = kKvLayers * kNS * kKW;
constexpr uint kBundle = oAside + 2u * kAsidePlane;
// the exchange: two halves used in turn; in a half, each slot has its own stretch
constexpr uint EXS = 12288u, kHalf = kNS * EXS, EBEST = 2u * kHalf;
constexpr uint kCacheWidth = kKW, kEmbeddingTable = 596u;
#endif
constexpr uint kLayRow = 24u;
constexpr uint kCtxMask = (1u << 23) - 1u; // places in the followers table, less one

#define PUT(p, i, value) ex[(meets & 1u) * kHalf + (p) * EXS + (i)] = __float_as_uint((float)(value))
#define GET(p, i) __uint_as_float(ex[((meets - 1u) & 1u) * kHalf + (p) * EXS + (i)])
#define BAR __syncthreads()
// rows dealt out beforehand: lane group s of S takes a fixed share
#define FOR_ROWS(r, R) for (uint r = (s * (R)) / S, r##_end = ((s + 1u) * (R)) / S; r < r##_end; r++)

#define LAST_ROWS (reinterpret_cast<const float *>(ex + ((meets - 1u) & 1u) * kHalf))
#define FROM_EX(o) ((o) == oA || (o) == oGT || (o) == oACT)
#define ROW(slot, r, cols) packed_row(pk, ptab, exrow, slot, r, cols)
#define DOTS(slot, r, o, cols)                                                                               \
    dot_one(ROW(slot, r, cols), exent, r, (FROM_EX(o) ? LAST_ROWS : B + (o)), cols, lane,                    \
            FROM_EX(o) ? EXS : kSlot)
#define DOTT(n, r, o, cols) DOTS(layer * 17u + (n), r, o, cols)

__device__ inline float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Cooperative launch keeps every block resident. A leader publishes its block's
// writes after the local barrier. The acquire/release arrivals form one chain;
// acquiring the completed generation makes every producer visible to the readers.
__device__ inline void publish(uint *arrivals, uint goal, uint tid) {
    __syncthreads();
    if (tid == 0) {
        cuda::atomic_ref<uint, cuda::thread_scope_device> count(*arrivals);
        count.fetch_add(1, cuda::memory_order_acq_rel);
        while (count.load(cuda::memory_order_acquire) < goal) {
        }
    }
    __syncthreads();
}
#define MEET                                                                                                 \
    {                                                                                                        \
        ++meets;                                                                                             \
        publish(stats + 7, meets * G, tid);                                                                  \
    }

// ** Σ √ ⅟ *   every slot: dst = src sized, times the learned weight
__device__ inline void size_to(float *B, uint od, uint os, const T *w, float *red, uint tid, uint lane,
                               uint sg) {
    for (uint p = 0; p < P; p++) {
        const float *src = B + p * kSlot + os;
        float ss = 0.0f;
        for (uint i = tid; i < kW; i += kThreads)
            ss += src[i] * src[i];
        ss = warp_sum(ss);
        if (lane == 0)
            red[p * kSG + sg] = ss;
    }
    BAR;
    for (uint p = 0; p < P; p++) {
        const float *src = B + p * kSlot + os;
        float *dst = B + p * kSlot + od;
        float total = 0.0f;
        for (uint q = 0; q < kSG; q++)
            total += red[p * kSG + q];
        float rs = rsqrtf(total / (float)kW + kEps);
        for (uint i = tid; i < kW; i += kThreads)
            dst[i] = src[i] * rs * (float)w[i];
    }
    BAR;
}
// ** Σ √ ⅟ * ++   every slot: x += d sized, times the learned weight; then x times one number
__device__ inline void size_add(float *B, const float *rows, const T *w, float after, float *red, uint tid,
                                uint lane, uint sg) {
    for (uint p = 0; p < P; p++) {
        const float *d = rows + p * EXS;
        float ss = 0.0f;
        for (uint i = tid; i < kW; i += kThreads)
            ss += d[i] * d[i];
        ss = warp_sum(ss);
        if (lane == 0)
            red[p * kSG + sg] = ss;
    }
    BAR;
    for (uint p = 0; p < P; p++) {
        const float *d = rows + p * EXS;
        float *x = B + p * kSlot + oX;
        float total = 0.0f;
        for (uint q = 0; q < kSG; q++)
            total += red[p * kSG + q];
        float rs = rsqrtf(total / (float)kW + kEps);
        for (uint i = tid; i < kW; i += kThreads)
            x[i] = (x[i] + d[i] * rs * (float)w[i]) * after;
    }
    BAR;
}

#ifdef LIGHTNING_TIMESTAMPS
__device__ inline unsigned long long device_time_ns() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}
#endif

#ifdef LIGHTNING_GEMMA_NVFP4
#include "../gemma4-31b/nvfp4.cuh"
#endif

#ifdef LIGHTNING_GEMMA_ASSISTANT
#include "../gemma4-31b/assistant.cuh"
#endif

extern "C" __global__ __launch_bounds__(1024) void lithos_forward(
    const uint *input_ids, uint *output_ids,
    const T *w1,      // the small sizing vectors and the layers' own numbers, copied by the runner
    const T *w2,      // second weight file: the per-layer table and its sizing weight
    const ulong *lay, // per layer: kind, head width, middle width, K/V source layer, 17 places
    const ulong *glb,
    uint *kv, // K plane then V plane: [K/V layer][position][512]

    uint turn_length, uint prompt_length, uint groups, uint *ex, float *scratch,
    const uint *pk,    // the packed tables
    const ulong *ptab, // per table: where it starts, where its side list starts, its exponent base
    const uint *exrow, const uint *exent,
    const uint *next4, // four likely followers of each single token
    uint *hist,        // per bundle: the text so far
    uint *stats,       // passes, right guesses
    uint guessing,     // 0: never accept a guess (one position a pass, for comparison)
    const uint *pairs, // followers of the last three and the last two tokens: places of (mark, follower,
                       // follower, unused)

    const uint *policy
#ifdef LIGHTNING_GEMMA_ASSISTANT
    , const T *draft_weights, const ulong *draft_offsets, float *draft_work
#endif
#ifdef LIGHTNING_GEMMA_NVFP4
    , unsigned char *nv_inputs
#endif
    ) {
#ifdef LIGHTNING_GEMMA_ASSISTANT
    __shared__ float draft_norm[1024];
#ifndef LIGHTNING_FIFTH_SLOT
    __shared__ float draft_scores[2048];
#endif
#endif
    __shared__ float2 rotation[2][P][128];
    __shared__ float query_row[kKW], current_key[kKW], current_value[kKW];
#ifdef LIGHTNING_GEMMA_31B
#ifdef LIGHTNING_FIFTH_SLOT
    // These three phases are disjoint. Sharing their storage fits the five-position
    // verifier in a resident block without moving attention rows to global memory.
    __shared__ union {
        struct {
            float key[P][kKW], value[P][kKW];
        } kv;
        float partial[32 * 16 * P];
        float scores[2048];
    } phase;
    auto &candidate_key = phase.kv.key;
    auto &candidate_value = phase.kv.value;
    auto &draft_scores = phase.scores;
#else
    __shared__ float candidate_key[P][kKW], candidate_value[P][kKW];
#endif
#endif
    __shared__ float red[P * kSG];
    __shared__ uint redi[P * kSG];
    __shared__ float redl[P * kSG];
    __shared__ uint ctl[12]; // 0..3 the slots' tokens, 4 which guess was right, 5 the new position, 6 whether
                             // the following slot was right too, 7 which slot follows (0: none)

    uint &fourth_proposal = ctl[11];
    const uint tid = threadIdx.x, lane = tid % 32, sg = tid / 32;
    const uint g = blockIdx.x, G = groups;
    const uint s = g * kSG + sg, S = G * kSG;

    float *B = scratch + g * kBundle;
#define AT(p, o) (B + (p) * kSlot + (o))

#ifdef LIGHTNING_GEMMA_31B
    float *KS = scratch + G * kBundle;
#else
    float *KS = B + oAside; // guessed slots' K, kept aside
#endif
    float *VS = KS + kAsidePlane;
    uint *HI = hist + g * (kMaxPos + 8u);
    uint *kplane = kv;
    uint *vplane = kv + kKvLayers * kMaxPos * kCacheWidth;

#ifdef LIGHTNING_GEMMA_NVFP4
#ifdef LIGHTNING_FOUR_SLOT
    // Draft attention and target tensor-core reductions occupy different phases.
#ifdef LIGHTNING_FIFTH_SLOT
    float *nv_partial = phase.partial;
#else
    float *nv_partial = draft_scores;
#endif
#else
    __shared__ float nv_partial[32 * 16 * 3];
#endif
    const auto *matrices = reinterpret_cast<const nvfp4::Matrix *>(ptab);
    const T *embedding = reinterpret_cast<const T *>(pk);
#endif
    uint meets = 0, pos = 0;
#ifdef LIGHTNING_TIMESTAMPS
    auto *ticks = reinterpret_cast<unsigned long long *>(stats + 8);
    if (g == 0 && tid == 0)
        ticks[0] = device_time_ns();
#endif

    if (tid == 0) {
        uint t0 = input_ids[0];
        HI[0] = t0;
        ctl[0] = t0;
        ctl[1] = (prompt_length > 1u) ? input_ids[1] : next4[4u * t0];
        ctl[2] = next4[4u * t0 + 1u];
        ctl[3] = 0u;
        ctl[7] = 0u;
        ctl[8] = 0u;
        if (P >= 4) {
            ctl[7] = 2;
            for (uint p = 1; p < 4; ++p)
                ctl[p] = p < prompt_length ? input_ids[p] : next4[4u * ctl[p - 1]];
            if (P == 5)
                fourth_proposal = prompt_length > 4 ? input_ids[4] : next4[4u * ctl[3]];
        } else if (prompt_length > 2u) {
            ctl[P - 1u] = input_ids[2];
            ctl[7] = P - 1u;
        }
    }
    BAR;

    while (pos < turn_length) {
        uint tk[5] = {ctl[0], ctl[1], ctl[2], ctl[3], P == 5 ? fourth_proposal : 0u};
        const uint cs = ctl[7]; // the slot that follows slot 1 this pass, or 0

        // All layers reuse two rotary schedules for the verifier positions.
        if (g < P * kQH)
            for (uint entry = tid; entry < 2 * P * 128; entry += kThreads) {
                const uint i = entry % 128, d = entry / 128 % P, kind = entry / (P * 128);
                const uint hw = kind ? 512u : 256u;
                const float inv = 1.0f / powf(kind ? 1000000.0f : 10000.0f, (float)(2u * i) / (float)hw);
                float sn, c;
                sincosf((pos + d) * inv, &sn, &c);
                rotation[kind][d][i] = make_float2(sn, c);
            }
        // # → ⊚   each slot's token row, unpacked from the packed output table
#ifdef LIGHTNING_GEMMA_NVFP4
        for (uint p = g; p < P; p += G)
            for (uint i = tid; i < kW; i += kThreads)
                scratch[p*kSlot + oX+i] = float(embedding[(ulong)tk[p]*kW+i])*kSqrtW;
#else
        {
            const uint *etab = pk + ptab[3u * kEmbeddingTable];
            const uint *xr = exrow + ptab[3u * kEmbeddingTable + 1u];
            const uint base = (uint)ptab[3u * kEmbeddingTable + 2u];
            for (uint p = 0; p < P; p++) {
                const uint3 *row = (const uint3 *)(etab + (ulong)tk[p] * (kW / 8u * 3u));
                float *X = AT(p, oX);
                for (uint i = tid; i < kW; i += kThreads) {
                    uint3 u = row[i / 8u];
                    uint k = i % 8u;
                    ulong lo = (ulong)u.x | ((ulong)u.y << 32);
                    uint f = (k < 5u) ? (uint)(lo >> (12u * k)) & 0xfffu
                                      : (k == 5u ? ((u.y >> 28) | ((u.z & 0xffu) << 4))
                                                 : ((u.z >> (12u * k - 64u)) & 0xfffu));
                    float v = expand_weight(f, base);
                    for (uint q = xr[tk[p]], q_end = xr[tk[p] + 1u]; q < q_end; q++) {
                        uint en = exent[q];
                        if ((en & 0xffffu) == i)
                            v = __uint_as_float(en & 0xffff0000u);
                    }
                    X[i] = v * kSqrtW;
                }
            }
        }
#endif
        BAR;

#ifndef LIGHTNING_GEMMA_31B
        // per-layer inputs for all 35 layers:  · ⊚
        FOR_ROWS(r, kPLI) {
            Scores v = DOTS(595u, r, oX, kW);
            if (lane == 0)
                for (uint p = 0; p < P; p++)
                    PUT(p, r, v[p] * kInvSqrtW);
        }
        MEET;
        for (uint p = 0; p < P; p++) {
            float *PLI = AT(p, oPLI);
            for (uint i = tid; i < kPLI; i += kThreads)
                PLI[i] = GET(p, i);
        }
        BAR;
        //  ** Σ √ ⅟ *  each layer's 256 sized;  # → ⊚  the table row scaled;  ++ ⊚
        {
            const T *nw = w2 + glb[3];
            for (uint p = 0; p < P; p++) {
                const T *ple = w2 + glb[1] + (ulong)tk[p] * kPLI;
                float *PLI = AT(p, oPLI);
                for (uint l = sg; l < kLayers; l += kSG) {
                    float ss = 0.0f;
                    for (uint i = lane; i < kPW; i += 32u) {
                        float v = PLI[l * kPW + i];
                        ss += v * v;
                    }
                    ss = warp_sum(ss);
                    float rs = rsqrtf(ss / (float)kPW + kEps);
                    for (uint i = lane; i < kPW; i += 32u) {
                        uint o = l * kPW + i;
                        PLI[o] = (PLI[o] * rs * (float)nw[i] + (float)ple[o] * 16.0f) * 0.7071067811865476f;
                    }
                }
            }
        }
        BAR;

#endif
        for (uint layer = 0; layer < kLayers; layer++) {
            const ulong *lr = lay + layer * kLayRow;
#if defined(LIGHTNING_GEMMA_31B) && defined(LIGHTNING_FIXED_31B_GEOMETRY)
            const uint kind = layer % 6 == 5, hw = kind ? 512 : 256, mid = 21504, src = layer;
#else
            const uint kind = (uint)lr[0], hw = (uint)lr[1], mid = (uint)lr[2], src = (uint)lr[3];
#endif
            const bool own = (src == layer);
            const uint qd = kQH * hw;
#ifdef LIGHTNING_GEMMA_31B
            const uint kv_heads = kind ? 4u : 16u;
            const uint key_offset = qd, value_offset = qd + kv_heads * hw;
#else
            constexpr uint kv_heads = 1u, key_offset = 4096u, value_offset = 4608u;
#endif
#define TAB(n) (w1 + lr[4u + (n)])

#ifdef LIGHTNING_GEMMA_NVFP4
            nvfp4::normalize_slots(scratch,TAB(0),red,nvfp4::buffer(nv_inputs,nvfp4::attention_input),
                                   matrices[layer*17+1].input_global);
#else
            size_to(B, oH, oX, TAB(0), red, tid, lane, sg);
#endif

            // Q, and K and V where this layer has its own
#ifdef LIGHTNING_GEMMA_NVFP4
            auto project = [&](uint role, uint rows, uint cols,
                               uint out_offset = 0, bool mult = false, uint mirror = 0) {
                auto *out = reinterpret_cast<float *>(ex + (meets & 1u) * kHalf) + out_offset;
                nvfp4::project(matrices[layer * 17 + role], rows, cols, out, EXS, nv_inputs,
                               nv_partial, mult, mirror, role, matrices[layer * 17 + 11].input_global);
            };
            project(1, qd, kW);
            project(3, kv_heads * hw, kW, key_offset, false,
                    kind ? value_offset - key_offset : 0);
            if (!kind)
                project(5, kv_heads * hw, kW, value_offset);
#else
            FOR_ROWS(r, qd) {
                Scores v = DOTT(1, r, oH, kW);
                if (lane == 0)
                    for (uint p = 0; p < P; p++)
                        PUT(p, r, v[p]);
            }
            if (own)
                FOR_ROWS(r, kv_heads * hw) {
#ifdef LIGHTNING_GEMMA_31B
                    if (kind) {
                        // Global layers use the K projection for both K and V, with distinct normalization.
                        Scores v = DOTT(3, r, oH, kW);
                        if (lane == 0)
                            for (uint p = 0; p < P; ++p) {
                                PUT(p, key_offset + r, v[p]);
                                PUT(p, value_offset + r, v[p]);
                            }
                        continue;
                    }
#endif
                    const PackedRow tables[] = {ROW(layer * 17u + 3, r, kW), ROW(layer * 17u + 5, r, kW)};
                    Scores values[2]{};
                    dot_rows(tables, exent, r, B + oH, kW, lane, kSlot, values);
                    const Scores kq = values[0], vq = values[1];
                    if (lane == 0)
                        for (uint p = 0; p < P; p++) {
                            PUT(p, key_offset + r, kq[p]);
                            PUT(p, value_offset + r, vq[p]);
                        }
                }
#endif
            MEET;
            // One block evaluates one (slot, head) at a time. Every participating
            // block keeps its own speculative KV so shared-KV layers can reuse it.
            for (uint job = g; job < P * kQH; job += G) {
                const uint p = job / kQH, h = job % kQH;
                const uint kv_head = h / (kQH / kv_heads);
                const uint head_offset = kv_head * hw;
                // Warp zero prepares this head's query. Six other warps prepare
                // K and V for the three positions in layers that produce KV.
                if (sg == 0 || (own && sg <= 2 * P)) {
                    const bool query = sg == 0, value = sg > P;
                    const uint slot = query ? p : (sg - 1u) % P;
                    const uint offset = query ? h * hw : (value ? value_offset : key_offset) + head_offset;
                    const float *row = LAST_ROWS + slot * EXS + offset;
                    float ss = 0.0f;
                    for (uint i = lane; i < hw; i += 32u)
                        ss += row[i] * row[i];
                    const float rs = rsqrtf(warp_sum(ss) / (float)hw + kEps);
                    const T *nw = query ? TAB(2) : TAB(4);
                    const uint half = hw / 2u;
                    const uint rotated = kind == 1u ? hw / 8u : half;
                    for (uint i = lane; i < half; i += 32u) {
                        float a = row[i] * rs, b = row[i + half] * rs;
                        if (!value) {
                            a *= (float)nw[i];
                            b *= (float)nw[i + half];
                            if (i < rotated) {
                                const float2 rot = rotation[kind][OFF(slot)][i];
                                const float sn = rot.x, c = rot.y;
                                const float x = a * c - b * sn;
                                b = b * c + a * sn;
                                a = x;
                            }
                        }
                        if (query) {
                            query_row[i] = a;
                            query_row[i + half] = b;
                        } else if (slot == 0) {
                            float *current = value ? current_value : current_key;
                            current[i] = a;
                            current[i + half] = b;
                            if (p == 0 && h % (kQH / kv_heads) == 0) {
                                uint *cache = (value ? vplane : kplane) +
                                              (layer * kMaxPos + pos) * kCacheWidth + head_offset;
                                cache[i] = __float_as_uint(a);
                                cache[i + half] = __float_as_uint(b);
                            }
                        } else {
#ifdef LIGHTNING_GEMMA_31B
                            float *local = value ? candidate_value[slot] : candidate_key[slot];
                            local[i] = a;
                            local[i + half] = b;
                            if (p != 0 || h % (kQH / kv_heads) != 0)
                                continue;
#endif
#ifdef LIGHTNING_FOUR_SLOT
                            // A linear proposal chain has one destination per position. Only the verified
                            // prefix becomes visible. A later pass overwrites the rejected suffix.
                            if (pos + slot < kMaxPos) {
                                uint *dst = (value ? vplane : kplane) +
                                    (layer * kMaxPos + pos + slot) * kCacheWidth + head_offset;
                                dst[i] = __float_as_uint(a);
                                dst[i + half] = __float_as_uint(b);
                            }
#else
                            float *saved =
                                (value ? VS : KS) + (layer * kNS + slot) * kCacheWidth + head_offset;
                            saved[i] = a;
                            saved[i + half] = b;
#endif
                        }
                    }
                }
                BAR;
                auto attend = [&](auto headWidth) {
                    constexpr uint per = decltype(headWidth)::value / 32u;

                    const uint t0 = (kind == 0u && pos + 1u > kWindow) ? (pos + 1u - kWindow) : 0u;
                    const uint oldest =
                        (kind == 0u && pos + OFF(p) + 1u > kWindow) ? (pos + OFF(p) + 1u - kWindow) : 0u;
                    float qv[per], acc[per];
                    float mx = -INFINITY, l = 0.0f;
                    for (uint m = 0; m < per; m++) {
                        qv[m] = query_row[lane + 32u * m];
                        acc[m] = 0.0f;
                    }
#ifdef LIGHTNING_GEMMA_NVFP4
                    // Preserve the single-position reduction order even when a KV row is provisional.
                    const uint first = oldest, last = pos + OFF(p);
#else
                    const uint first = t0, last = pos;
#endif
                    for (uint t = first + sg; t <= last; t += kSG) {
                        uint base = (src * kMaxPos + t) * kCacheWidth + head_offset + lane;
#ifdef LIGHTNING_GEMMA_NVFP4
                        const uint slot = P >= 4 ? t - pos : (t == last ? p : 1u);
                        const float *key_row = t < pos ? reinterpret_cast<float *>(kplane + base) :
                                               t == pos ? current_key + lane : candidate_key[slot] + lane;
                        const float *value_row = t < pos ? reinterpret_cast<float *>(vplane + base) :
                                                 t == pos ? current_value + lane : candidate_value[slot] + lane;
#endif
                        float dd = 0.0f;
                        for (uint m = 0; m < per; m++) {
#ifdef LIGHTNING_GEMMA_NVFP4
                            float kk = key_row[32u * m];
#else
                            float kk = (own && t == pos) ? current_key[lane + 32u * m]
                                                         : __uint_as_float(kplane[base + 32u * m]);
#endif
                            dd += qv[m] * kk;
                        }
                        const float score = warp_sum(dd);
                        const bool on = t >= oldest;
                        const float m_new = on ? max(mx, score) : mx;
                        const float corr = (mx == -INFINITY && !on) ? 1.0f : expf(mx - m_new);
                        const float pr = on ? expf(score - m_new) : 0.0f;
                        l = l * corr + pr;
                        mx = m_new;
                        for (uint m = 0; m < per; m++) {
#ifdef LIGHTNING_GEMMA_NVFP4
                            float vv = value_row[32u * m];
#else
                            float vv = (own && t == pos) ? current_value[lane + 32u * m]
                                                         : __uint_as_float(vplane[base + 32u * m]);
#endif
                            acc[m] = acc[m] * corr + pr * vv;
                        }
                    }
#ifndef LIGHTNING_GEMMA_NVFP4
                    // A chained guess attends to its parent before attending to itself.
                    if (sg == 0u && p != 0u)
                        for (uint via = (p == cs ? 1u : p); via <= p; ++via) {
#ifdef LIGHTNING_GEMMA_31B
                            const float *via_key = candidate_key[via] + lane;
                            const float *via_value = candidate_value[via] + lane;
#else
                            uint a = (src * kNS + via) * kKW + lane;
                            const float *via_key = KS + a, *via_value = VS + a;
#endif
                            float dd = 0.0f;
                            for (uint m = 0; m < per; m++)
                                dd += qv[m] * via_key[32u * m];
                            float score = warp_sum(dd);
                            float m_new = max(mx, score);
                            float corr = expf(mx - m_new), pr = expf(score - m_new);
                            l = l * corr + pr;
                            for (uint m = 0; m < per; m++)
                                acc[m] = acc[m] * corr + pr * via_value[32u * m];
                            mx = m_new;
                        }
#endif
                    // Rescale the warp-local softmax sums to a common maximum,
                    // then assign each output dimension to one thread for the join.
                    if (lane == 0)
                        red[p * kSG + sg] = mx;
                    BAR;
                    {
                        float *PART = AT(p, oPART);
                        float M = -INFINITY;
                        for (uint q = 0; q < kSG; q++)
                            M = max(M, red[p * kSG + q]);
                        float f = (l > 0.0f) ? expf(mx - M) : 0.0f;
                        for (uint m = 0; m < per; m++)
                            PART[sg * kKW + lane + 32u * m] = acc[m] * f;
                        if (lane == 0)
                            redl[p * kSG + sg] = l * f;
                    }
                    BAR;
                    for (uint dim = tid; dim < hw; dim += kThreads) {
                        const float *PART = AT(p, oPART);
                        float Lsum = 0.0f, sum = 0.0f;
                        for (uint q = 0; q < kSG; q++) {
                            Lsum += redl[p * kSG + q];
                            sum += PART[q * kKW + dim];
                        }
#ifdef LIGHTNING_GEMMA_NVFP4
                        nvfp4::emit(sum / Lsum, matrices[layer * 17 + 6].input_global,
                                    nvfp4::buffer(nv_inputs, nvfp4::attention_result), p, h * hw + dim);
#else
                        PUT(p, h * hw + dim, sum / Lsum);
#endif
                    }
                };
                if (hw == 256u)
                    attend(std::integral_constant<uint, 256>{});
                else
                    attend(std::integral_constant<uint, 512>{});
                BAR;
            }
            MEET;

            // ·  ** Σ √ ⅟ *  ++
#ifdef LIGHTNING_GEMMA_NVFP4
            project(6, kW, qd);
#else
            FOR_ROWS(r, kW) {
                Scores v = DOTT(6, r, oA, qd);
                if (lane == 0)
                    for (uint p = 0; p < P; p++)
                        PUT(p, r, v[p]);
            }
#endif
            MEET;
#ifdef LIGHTNING_GEMMA_NVFP4
            nvfp4::add_residual(scratch,LAST_ROWS,EXS,TAB(7),1.0f,red);
#else
            size_add(B, LAST_ROWS, TAB(7), 1.0f, red, tid, lane, sg);
#endif

            // ** Σ √ ⅟ *  · · ⊚
#ifdef LIGHTNING_GEMMA_NVFP4
            nvfp4::normalize_slots(scratch,TAB(8),red,nvfp4::buffer(nv_inputs,nvfp4::mlp_input),
                                   matrices[layer*17+9].input_global);
#else
            size_to(B, oH, oX, TAB(8), red, tid, lane, sg);
#endif
#ifdef LIGHTNING_GEMMA_NVFP4
            project(9, mid, kW);
            project(10, mid, kW, 0, true);
#else
            FOR_ROWS(r, mid) {
                const PackedRow tables[] = {ROW(layer * 17u + 9, r, kW), ROW(layer * 17u + 10, r, kW)};
                Scores values[2]{};
                dot_rows(tables, exent, r, B + oH, kW, lane, kSlot, values);
                const Scores gv = values[0], uv = values[1];
                if (lane == 0)
                    for (uint p = 0; p < P; p++)
                        PUT(p, r, gelu(gv[p]) * uv[p]);
            }
#endif
            MEET;

            // ·  ** Σ √ ⅟ *  ++
#ifdef LIGHTNING_GEMMA_NVFP4
            project(11, kW, mid);
#else
            FOR_ROWS(r, kW) {
                Scores v = DOTT(11, r, oACT, mid);
                if (lane == 0)
                    for (uint p = 0; p < P; p++)
                        PUT(p, r, v[p]);
            }
#endif
            MEET;
#ifdef LIGHTNING_GEMMA_31B
#ifdef LIGHTNING_GEMMA_NVFP4
            nvfp4::add_residual(scratch,LAST_ROWS,EXS,TAB(12),(float)TAB(16)[0],red);
#else
            size_add(B, LAST_ROWS, TAB(12), (float)TAB(16)[0], red, tid, lane, sg);
#endif
#else
            size_add(B, LAST_ROWS, TAB(12), 1.0f, red, tid, lane, sg);

            // per-layer input:  · ⊚ *
            FOR_ROWS(r, kPW) {
                Scores gv = DOTT(13, r, oX, kW);
                if (lane == 0)
                    for (uint p = 0; p < P; p++)
                        PUT(p, r, gelu(gv[p]) * AT(p, oPLI)[layer * kPW + r]);
            }
            MEET;
            //  ·  ** Σ √ ⅟ *  ++   then  *  the layer's own number
            FOR_ROWS(r, kW) {
                Scores v = DOTT(14, r, oGT, kPW);
                if (lane == 0)
                    for (uint p = 0; p < P; p++)
                        PUT(p, r, v[p]);
            }
            MEET;
            size_add(B, LAST_ROWS, TAB(15), (float)TAB(16)[0], red, tid, lane, sg);
#endif
#undef TAB
        }

        // ** Σ √ ⅟ *  · △ #   each slot's best row
#if defined(LIGHTNING_GEMMA_31B) && defined(LIGHTNING_SKIP_PROMPT_HEAD)
        // The caller already supplied every successor until a slot reaches the last prompt token.
        const bool need_logits = pos + P >= prompt_length;
#else
        constexpr bool need_logits = true;
#endif
        if (need_logits) {
#ifdef LIGHTNING_GEMMA_NVFP4
            nvfp4::normalize_slots(scratch,w1+glb[4],red,nullptr,0);
            cooperative_groups::this_grid().sync();
            // Each block scores thousands of vocabulary rows against the same small
            // vector. Its private copy is used for the head scan only.
            if (g != 0)
                for (uint slot = 0; slot < P; ++slot)
                    for (uint i = tid; i < kW; i += kThreads)
                        AT(slot, oH)[i] = scratch[slot * kSlot + oH + i];
            BAR;
#else
            size_to(B, oH, oX, w1 + glb[4], red, tid, lane, sg);
#endif
            float best[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
            uint bi[5] = {0u, 0u, 0u, 0u};
            FOR_ROWS(r, kVocab) {
#ifdef LIGHTNING_GEMMA_NVFP4
                auto v = nvfp4::head(embedding, r, B + oH, lane);
#else
                Scores v = DOTS(kEmbeddingTable, r, oH, kW);
#endif
                for (uint p = 0; p < P; p++)
                    if (v[p] > best[p]) {
                        best[p] = v[p];
                        bi[p] = r;
                    }
            }
            if (lane == 0)
                for (uint p = 0; p < P; p++) {
                    red[p * kSG + sg] = best[p];
                    redi[p * kSG + sg] = bi[p];
                }
            BAR;
            if (tid == 0)
                for (uint p = 0; p < P; p++) {
                    float bv = red[p * kSG];
                    uint bb = redi[p * kSG];
                    for (uint i = 1; i < kSG; i++) {
                        float v = red[p * kSG + i];
                        uint vi = redi[p * kSG + i];
                        if (v > bv || (v == bv && vi < bb)) {
                            bv = v;
                            bb = vi;
                        }
                    }
                    ex[EBEST + p * (2u * G) + g] = __float_as_uint(bv);
                    ex[EBEST + p * (2u * G) + G + g] = bb;
                }
        }
        MEET;

        // △ # ←  every bundle works out the same answers and the same next step for itself
        if (tid == 0) {
            uint ans[5] = {0u, 0u, 0u, 0u};
            for (uint p = 0; need_logits && p < P; p++) {
                float bv = __uint_as_float(ex[EBEST + p * (2u * G)]);
                uint bb = ex[EBEST + p * (2u * G) + G];
                for (uint i = 1; i < G; i++) {
                    float v = __uint_as_float(ex[EBEST + p * (2u * G) + i]);
                    uint vi = ex[EBEST + p * (2u * G) + G + i];
                    if (v > bv || (v == bv && vi < bb)) {
                        bv = v;
                        bb = vi;
                    }
                }
                ans[p] = bb;
            }
            uint t1 = ans[0]; // what the model says follows position pos
            if (g == 0)
                output_ids[pos] = t1;
            uint next =
                (pos + 1u < prompt_length) ? input_ids[pos + 1u] : t1; // what is actually fed at pos + 1
            // what the slots of a wrong guess said last pass, against what truly came (counted only)
            if (g == 0 && ctl[8] != 0u && pos + 1u >= prompt_length) {
                stats[3] += 1u;
                if (ctl[9] == t1)
                    stats[2] += 1u;
                else if (ctl[8] > 1u && ctl[10] == t1)
                    stats[4] += 1u;
            }
            uint right = 0u, chain = 0u;
            if (guessing != 0u && pos + 1u < turn_length)
                for (uint p = 1; p < (P >= 4 ? 2u : P); p++)
                    if (right == 0u && p != cs && tk[p] == next)
                        right = p;
            uint newpos = pos + 1u;
            HI[pos + 1u] = next;
            if (right != 0u) {
                uint t2 = ans[right]; // what the model says follows position pos + 1
                if (g == 0)
                    output_ids[pos + 1u] = t2;
                next = (pos + 2u < prompt_length) ? input_ids[pos + 2u] : t2;
                newpos = pos + 2u;
                HI[pos + 2u] = next;
                // the following slot stood two positions on, behind slot 1's guess: right too when the token
                // fed there is its own
                if (cs != 0u && right == 1u && pos + 2u < turn_length && tk[cs] == next) {
                    uint t3 = ans[cs];
                    if (g == 0)
                        output_ids[pos + 2u] = t3;
                    next = (pos + 3u < prompt_length) ? input_ids[pos + 3u] : t3;
                    newpos = pos + 3u;
                    chain = 1u;
                    HI[pos + 3u] = next;
                    for (uint p = 3; p < P && newpos < turn_length && tk[p] == next; ++p) {
                        if (!g)
                            output_ids[newpos] = ans[p];
                        ++newpos;
                        next = newpos < prompt_length ? input_ids[newpos] : ans[p];
                        HI[newpos]=next;
                        ++chain;
                    }
                }
            }
            if (g == 0) {
#ifdef LIGHTNING_TIMESTAMPS
                if (pos < prompt_length && newpos >= prompt_length) {
                    ticks[1] = device_time_ns();
                    stats[14] = newpos - prompt_length + 1u;
                }
                if (newpos == turn_length)
                    ticks[2] = device_time_ns();
#endif
                stats[0] += 1u;
                stats[1] += (right != 0u) ? 1u + chain : 0u;
            }
            // Guesses for the pass to come: they read no weights. Two for the next position (round 0); then,
            // taking the first of them as said, one for the position after it (round 1). A guess has a
            // source: 0 the prompt (known), 1 2 3 what followed the same last three, two, one tokens earlier
            // in this text, 4 5 the table's followers of the last three, the last two, 6 the followers of the
            // last token. They are tried in the order 0 1 2 4 3 5 6.
            uint gs[2] = {0u, 0u}, gsrc[2] = {6u, 6u}, fol = 0u, fsrc = 6u;
            for (uint round = 0; round < 2u; round++) {
                uint np_ = newpos + round, last = (round == 0u) ? next : gs[0];
                if (round == 1u)
                    HI[np_] = last; // only for the search below; the true token is written next pass
                uint cand[12], csrc[12];
                uint n = 0;
                if (np_ + 1u < prompt_length) {
                    cand[n] = input_ids[np_ + 1u];
                    csrc[n++] = 0u;
                }
                uint found = 0xffffffffu, fk = 0u;
                for (uint k = 3; k >= 1u && found == 0xffffffffu; k--) {
                    if (np_ + 1u <= k)
                        continue;
                    for (int i = (int)np_ - (int)k; i >= 0 && found == 0xffffffffu; i--) {
                        bool same = true;
                        for (uint j = 0; j < k; j++)
                            same = same && (HI[(uint)i + j] == HI[np_ + 1u - k + j]);
                        if (same) {
                            found = HI[(uint)i + k];
                            fk = k;
                        }
                    }
                }
                // the table: a place found by a hash of the tokens and recognised by 14 bits of a second
                // hash. (A false match only costs a wrong guess; no guess can change the text.)
                uint tf[2][2];
                bool th[2] = {false, false};
                for (uint k = 3u; k >= 2u; k--) {
                    if (np_ + 1u < k)
                        continue;
                    uint a = HI[np_ + 1u - k], b = HI[np_ + 2u - k], c = (k == 3u) ? last : 0u;
                    uint h = (a * 0x9E3779B1u) ^ (b * 0x85EBCA6Bu);
                    uint chk = a * 0x165667B1u + b * 0xD3A2646Cu + k;
                    if (k == 3u) {
                        h ^= (c * 0xC2B2AE35u) ^ 0x27D4EB2Fu;
                        chk += c * 0xFD7046C5u;
                    }
                    chk >>= 18u;
#ifdef LIGHTNING_FOLLOWER_OVERLAY
                    for (uint bank = 0; bank < 2 && !th[3u - k]; ++bank) {
                        uint pos_hash = h & kCtxMask;
#else
                    {
                        uint pos_hash = h & kCtxMask;
                        constexpr uint bank = 0;
#endif
                        for (uint probe = 0; probe < 32u; probe++) {
                            uint k0 = pairs[4u * (bank * (kCtxMask + 1u) + pos_hash)];
                            if (k0 == 0xffffffffu)
                                break;
                            if (k0 == chk) {
                                tf[3u - k][0] = pairs[4u * (bank * (kCtxMask + 1u) + pos_hash) + 1u];
                                tf[3u - k][1] = pairs[4u * (bank * (kCtxMask + 1u) + pos_hash) + 2u];
                                th[3u - k] = true;
                                break;
                            }
                            pos_hash = (pos_hash + 1u) & kCtxMask;
                        }
                    }
                }
                if (found != 0xffffffffu && fk >= 2u) {
                    cand[n] = found;
                    csrc[n++] = 4u - fk;
                }
                if (th[0]) {
                    cand[n] = tf[0][0];
                    csrc[n++] = 4u;
                    cand[n] = tf[0][1];
                    csrc[n++] = 4u;
                }
                if (found != 0xffffffffu && fk == 1u) {
                    cand[n] = found;
                    csrc[n++] = 3u;
                }
                if (th[1]) {
                    cand[n] = tf[1][0];
                    csrc[n++] = 5u;
                    cand[n] = tf[1][1];
                    csrc[n++] = 5u;
                }
                for (uint j = 0; j < 4u; j++) {
                    cand[n] = next4[4u * last + j];
                    csrc[n++] = 6u;
                }
                if (round == 0u) {
                    uint chosen = 0;
                    gs[0] = cand[0];
                    gs[1] = cand[0];
                    for (uint j = 0; j < n && chosen < 2u; j++) {
                        bool dup = false;
                        for (uint q = 0; q < chosen; q++)
                            dup = dup || (gs[q] == cand[j]);
                        if (!dup) {
                            gs[chosen] = cand[j];
                            gsrc[chosen] = csrc[j];
                            chosen++;
                        }
                    }
                } else {
                    fol = cand[0];
                    fsrc = csrc[0];
                }
            }

            // The policy chooses a second proposal or a follower of the first proposal.
            uint ncs = 0u;
            ctl[1] = gs[0];
            ctl[2] = gs[1];
            if (gsrc[0] == 0u || policy[(gsrc[0] * 7u + gsrc[1]) * 7u + fsrc] != 0u) {
                ctl[2] = fol;
                ncs = 2u;
            }
            if (P >= 4) {
                ctl[2]=fol;
                ctl[3]=newpos+3<prompt_length ? input_ids[newpos+3] : next4[4u*fol];
                if (P == 5)
                    fourth_proposal = newpos + 4 < prompt_length ? input_ids[newpos + 4] : next4[4u * ctl[3]];
                ncs=2;
            }
            ctl[8] = (right == 0u) ? ((cs == 0u) ? 2u : 1u) : 0u;
            ctl[9] = ans[1];
            ctl[10] = ans[2];
            ctl[0] = next;
            ctl[4] = right;
            ctl[5] = newpos;
            ctl[6] = chain;
            ctl[7] = ncs;
        }
        BAR;
#ifndef LIGHTNING_FOUR_SLOT
        // a right guess: its K and V, kept aside, go into the cache at the position it stood for
        uint right = ctl[4];
        if (right != 0u && g == 0u)
            for (uint step = 0; step <= ctl[6]; step++) {
                uint from = step == 0 ? right : (step == 1 ? cs : 3u);
                for (uint kl = 0; kl < kKvLayers; kl++) {
                    uint dst = (kl * kMaxPos + pos + 1u + step) * kCacheWidth;
                    uint a = (kl * kNS + from) * kCacheWidth;
#ifdef LIGHTNING_GEMMA_31B
                    const uint used = kl % 6 == 5 ? 4 * 512 : 16 * 256;
#else
                    const uint used = kCacheWidth;
#endif
                    for (uint i = tid; i < used; i += kThreads) {
                        kplane[dst + i] = __float_as_uint(KS[a + i]);
                        vplane[dst + i] = __float_as_uint(VS[a + i]);
                    }
                }
            }
#endif
#ifdef LIGHTNING_GEMMA_ASSISTANT
#include "../gemma4-31b/assistant_step.cuh"
#endif
        pos = ctl[5];
        BAR;
    }
}
