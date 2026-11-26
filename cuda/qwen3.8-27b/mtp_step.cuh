// The MTP decoder maintains its own causal KV history. Install the accepted
// verifier positions first, then recursively predict the second chain token.
uint newpos = pos + advance;
const auto *mp = (const uint *)bindings[14];
const auto *mrows = (const uint *)bindings[15];
const auto *mex = (const uint *)bindings[16];
const auto *md = (const ulong *)bindings[17];
const auto *mn = (const ulong *)bindings[18];
const auto *mw = (const BFloat *)bindings[19];
auto *joined = (float *)bindings[20] + g * slots * 2 * hidden;
norm(x, h, small + small_desc[64 * small_roles], red, tid);
for (uint step = 0; step < 2; ++step) {
    if (step && (newpos < length || newpos + 2 >= end))
        break;
    // h holds the final normalized target/draft state. In the recursive
    // call, broadcast the state of the final accepted verifier position.
    if (step) {
        for (uint p = 0; p < 3; ++p)
            for (uint i = tid; i < hidden; i += 1024)
                x[p * hidden + i] = h[(advance - 1) * hidden + i];
        __syncthreads();
        norm(x, h, mw + mn[9], red, tid);
    } else {
        norm(h, x, mw + mn[9], red, tid);
    }
    for (uint p = 0; p < 3; ++p) {
        uint token = step ? tokens[1] : hist[pos + p + 1];
        for (uint i = tid; i < hidden; i += 1024) {
            joined[p * 2 * hidden + hidden + i] = (step ? h : x)[p * hidden + i];
            x[p * hidden + i] = embed(pk, desc + 3 * 640, xr, xe, token, i);
        }
    }
    __syncthreads();
    norm(x, h, mw + mn[10], red, tid);
    for (uint p = 0; p < 3; ++p)
        for (uint i = tid; i < hidden; i += 1024)
            joined[p * 2 * hidden + i] = h[p * hidden + i];
    __syncthreads();
    ROWS(r, hidden) {
        auto v = dot_one(packed_row(mp, md, mrows, 10, r, 2 * hidden), mex, r, joined, 2 * hidden, lane,
                         2 * hidden);
        if (!lane)
            for (uint p = 0; p < 3; ++p)
                down[p * stride + r] = v[p];
    }
    WAIT();
    for (uint p = 0; p < 3; ++p)
        for (uint i = tid; i < hidden; i += 1024)
            x[p * hidden + i] = down[p * stride + i];
    __syncthreads();
    run_layer(0, step ? newpos : pos, true);
    if (newpos < length || newpos + 1 >= end)
        break;
    norm(x, h, mw + mn[11], red, tid);
    const uint src = step ? 0 : advance - 1;
    float high = -INFINITY;
    uint id = 0;
    ROWS(r, vocab) {
        auto v = dot_one(packed_row(pk, desc, xr, 641, r, hidden), xe, r, h, hidden, lane, hidden);
        if (v[src] > high) {
            high = v[src];
            id = r;
        }
    }
    if (!lane) {
        red[warp] = high;
        local_id[warp] = id;
    }
    __syncthreads();
    if (!tid) {
        uint best = 0;
        for (uint j = 1; j < 32; ++j)
            if (red[j] > red[best])
                best = j;
        b[g] = red[best];
        b[G + g] = __uint_as_float(local_id[best]);
    }
    WAIT();
    if (!tid) {
        uint best = 0;
        for (uint j = 1; j < G; ++j)
            if (b[j] > b[best])
                best = j;
        tokens[step + 1] = __float_as_uint(b[G + best]);
        hist[newpos + step + 1] = tokens[step + 1];
    }
    __syncthreads();
}
