// Eight BF16 values per three words, with exact outliers in a per-row side table.
#include <cstdint>

extern "C" int pack_rows(const uint16_t *src, int rows, int cols, int base, uint32_t *dst, uint32_t *counts,
                         uint32_t *exceptions, uint32_t *written) {
    uint32_t out = 0;
    for (int row = 0; row < rows; ++row) {
        const auto begin = out;
        for (int col = 0; col < cols; col += 8) {
            uint32_t f[8];
            for (int j = 0; j < 8; ++j) {
                uint16_t bits = src[j];
                int exp = ((bits >> 7) & 255) - base;
                if (exp < 0 || exp >= 16) {
                    exceptions[out++] = (uint32_t(bits) << 16) | (col + j);
                    f[j] = 0;
                } else {
                    f[j] = ((bits >> 15) << 11) | (exp << 7) | (bits & 127);
                }
            }
            dst[0] = f[0] | (f[1] << 12) | (f[2] << 24);
            dst[1] = (f[2] >> 8) | (f[3] << 4) | (f[4] << 16) | (f[5] << 28);
            dst[2] = (f[5] >> 4) | (f[6] << 8) | (f[7] << 20);
            src += 8;
            dst += 3;
        }
        counts[row] = out - begin;
    }
    *written = out;
    return 0;
}

// Independently walk the serialized words and row side tables as a decoder would.
extern "C" int verify_rows(const uint16_t *src, int rows, int cols, int base, const uint32_t *packed,
                           const uint32_t *counts, const uint32_t *entries, uint32_t nentries) {
    uint32_t cursor = 0;
    for (int row = 0; row < rows; ++row) {
        uint32_t stop = cursor + counts[row];
        if (stop > nentries)
            return 0;
        for (int col = 0; col < cols; col += 8, packed += 3) {
            for (int j = 0; j < 8; ++j) {
                int word = (12 * j) / 32, shift = (12 * j) % 32;
                uint32_t code = packed[word] >> shift;
                if (shift > 20)
                    code |= packed[word + 1] << (32 - shift);
                uint16_t bits = ((code & 0x800) << 4) | ((base << 7) + (code & 0x7ff));
                if (cursor < stop && (entries[cursor] & 65535u) == unsigned(col + j))
                    bits = entries[cursor++] >> 16;
                if (bits != *src++)
                    return 0;
            }
        }
        if (cursor != stop)
            return 0;
    }
    return cursor == nentries;
}
