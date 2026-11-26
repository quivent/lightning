// Called by every resident block after the accepted target KV rows have been committed.
if (guessing && ctl[5] >= prompt_length && ctl[5] < turn_length) {
    MEET;
    uint draft_id = ctl[0], newpos = ctl[5];
    uint source_slot = ctl[6] >= 2 ? ctl[6] + 1 : (ctl[6] ? cs : ctl[4]);
    float *input = draft_work, *projected = input + 10752, *temp = projected + 16384, *query = temp + 16384;
#ifdef LIGHTNING_FOURTH_ASSISTANT
    constexpr uint draft_steps = 4;
#elif defined(LIGHTNING_THIRD_ASSISTANT)
    constexpr uint draft_steps = 3;
#else
    constexpr uint draft_steps = 2;
#endif
    for (uint step = 0; step < draft_steps && newpos + 1 + step < turn_length; ++step) {
#ifndef LIGHTNING_GEMMA_NVFP4
        const uint *xr = exrow + ptab[3u * kEmbeddingTable + 1];
        const uint3 *row =
            reinterpret_cast<const uint3 *>(pk + ptab[3u * kEmbeddingTable]) + (ulong)draft_id * (kW / 8);
#endif
        for (uint i = g * kThreads + tid; i < kW; i += G * kThreads) {
#ifdef LIGHTNING_GEMMA_NVFP4
            float w = float(embedding[(ulong)draft_id*kW+i]);
#else
            uint j = i % 8, bit = j * 12, word = bit / 32, shift = bit % 32;
            const uint *words = reinterpret_cast<const uint *>(row + i / 8);
            uint code = words[word] >> shift;
            if (shift > 20)
                code |= words[word + 1] << (32 - shift);
            float w = expand_weight(code & 4095, ptab[3u * kEmbeddingTable + 2]);
            for (uint e = xr[draft_id]; e < xr[draft_id + 1]; ++e)
                if ((exent[e] & 65535) == i)
                    w = __uint_as_float(exent[e] & 0xffff0000u);
#endif
            input[i] = w * kSqrtW;
            if (!step) {
#ifdef LIGHTNING_GEMMA_NVFP4
                input[kW + i] = scratch[source_slot*kSlot+oH+i];
#else
                input[kW + i] = AT(source_slot, oH)[i];
#endif
            }
        }
        MEET;
        auto weight = [&](uint index) { return draft_weights + draft_offsets[index]; };
        FOR_ROWS(r, 1024u) {
            float v = draft_dot(weight(0) + (ulong)r * 10752, input, 10752, lane);
            if (!lane)
                projected[r] = v;
        }
        MEET;
        float residual = projected[tid];
        for (uint l = 0; l < 4; ++l) {
            uint index = 4 + 11 * l, width = l == 3 ? 512 : 256, qwidth = 32 * width;
            auto normalize = [&](float value, uint w) {
                draft_norm[tid] = value * draft_rms(value, red, tid) * float(weight(w)[tid]);
                BAR;
            };
            normalize(residual, index);
            FOR_ROWS(r, qwidth) {
                float v = draft_dot(weight(index + 1) + (ulong)r * 1024, draft_norm, 1024, lane);
                if (!lane)
                    query[r] = v;
            }
            MEET;
            if (g < 32)
                draft_attention(query, weight(index + 2), kplane, vplane, temp, g, width, newpos, l == 3, tid,
                                query_row, draft_scores, red);
            MEET;
            FOR_ROWS(r, 1024u) {
                float v = draft_dot(weight(index + 3) + (ulong)r * qwidth, temp, qwidth, lane);
                if (!lane)
                    projected[r] = v;
            }
            MEET;
            float v = projected[tid];
            residual += v * draft_rms(v, red, tid) * float(weight(index + 4)[tid]);
            normalize(residual, index + 5);
            FOR_ROWS(r, 8192u) {
                float gate = draft_dot(weight(index + 6) + (ulong)r * 1024, draft_norm, 1024, lane);
                float up = draft_dot(weight(index + 7) + (ulong)r * 1024, draft_norm, 1024, lane);
                if (!lane)
                    temp[r] = gelu(gate) * up;
            }
            MEET;
            FOR_ROWS(r, 1024u) {
                float down = draft_dot(weight(index + 8) + (ulong)r * 8192, temp, 8192, lane);
                if (!lane)
                    projected[r] = down;
            }
            MEET;
            v = projected[tid];
            residual = (residual + v * draft_rms(v, red, tid) * float(weight(index + 9)[tid])) *
                       float(weight(index + 10)[0]);
        }
        draft_norm[tid] = residual * draft_rms(residual, red, tid) * float(weight(2)[tid]);
        BAR;
        if (step + 1 < draft_steps) {
            FOR_ROWS(r, kW) {
                float v = draft_dot(weight(1) + (ulong)r * 1024, draft_norm, 1024, lane);
                if (!lane)
                    input[kW + r] = v;
            }
        }
        float best = -INFINITY;
        uint id = 0;
        FOR_ROWS(r, kVocab) {
            float v = draft_dot(weight(3) + (ulong)r * 1024, draft_norm, 1024, lane);
            if (v > best) {
                best = v;
                id = r;
            }
        }
        if (!lane) {
            red[sg] = best;
            redi[sg] = id;
        }
        BAR;
        if (!tid) {
            uint b = 0;
            for (uint j = 1; j < 32; ++j)
                if (red[j] > red[b])
                    b = j;
            temp[g] = red[b];
            temp[G + g] = __uint_as_float(redi[b]);
        }
        MEET;
        if (!tid) {
            uint b = 0;
            for (uint j = 1; j < G; ++j)
                if (temp[j] > temp[b])
                    b = j;
            uint token = __float_as_uint(temp[G + b]);
            if (step == 3)
                fourth_proposal = token;
            else
                ctl[step + 1] = token;
            ctl[7] = 2;
        }
        BAR;
        draft_id = step == 3 ? fourth_proposal : ctl[step + 1];
    }
#if (defined(LIGHTNING_FOUR_SLOT) && !defined(LIGHTNING_THIRD_ASSISTANT)) ||                                 \
    (defined(LIGHTNING_FIFTH_SLOT) && !defined(LIGHTNING_FOURTH_ASSISTANT))
    // Extend the learned sequence using the strongest matching suffix or table follower.
    const uint end = newpos + draft_steps;
    if (!tid && end + 1 < turn_length) {
        for (uint i = 1; i <= draft_steps; ++i)
            HI[newpos + i] = ctl[i];
        const uint last_token = ctl[draft_steps];
        uint token = next4[4u * last_token];
        bool found = false;
        for (uint len = 3; len >= 1 && !found; --len) {
            for (int start = int(end) - int(len); start >= 0; --start) {
                bool match = true;
                for (uint j = 0; j < len; ++j)
                    match &= HI[start + j] == HI[end + 1 - len + j];
                if (match) {
                    token = HI[start + len];
                    found = true;
                    break;
                }
            }
            if (!found && len >= 2) {
                uint a = HI[end + 1 - len], b = HI[end + 2 - len], c = last_token;
                uint hash = a * 0x9E3779B1u ^ b * 0x85EBCA6Bu;
                uint tag = a * 0x165667B1u + b * 0xD3A2646Cu + len;
                if (len == 3) {
                    hash ^= c * 0xC2B2AE35u ^ 0x27D4EB2Fu;
                    tag += c * 0xFD7046C5u;
                }
                for (uint j = 0; j < 32; ++j) {
                    const uint *row = pairs + 4 * ((hash + j) & kCtxMask);
                    if (row[0] == 0xffffffffu)
                        break;
                    if (row[0] == (tag >> 18)) {
                        token = row[1];
                        found = true;
                        break;
                    }
                }
            }
        }
        if (P == 5)
            fourth_proposal = token;
        else
            ctl[3] = token;
    }
    BAR;
#endif
}
