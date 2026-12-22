#ifndef QS_STAGE3_SAMPLE_NTT_CUH
#define QS_STAGE3_SAMPLE_NTT_CUH

#include "../stage2/reductions.cuh"
#include <stdint.h>

namespace qs_stage3 {

#ifdef __CUDA_ARCH__
__constant__
#else
static constexpr
#endif
uint64_t kKeccakRC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL,
    0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL,
    0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL,
    0x0000000080000001ULL, 0x8000000080008008ULL
};

QS_HD inline uint64_t rotl64(uint64_t x, unsigned int n)
{
    return (n == 0U) ? x : ((x << n) | (x >> (64U - n)));
}

QS_HD inline void keccak_f1600(uint64_t st[25])
{
    static const unsigned int rot[24] = {
        1U, 3U, 6U, 10U, 15U, 21U, 28U, 36U, 45U, 55U, 2U, 14U,
        27U, 41U, 56U, 8U, 25U, 43U, 62U, 18U, 39U, 61U, 20U, 44U
    };
    static const unsigned int piln[24] = {
        10U, 7U, 11U, 17U, 18U, 3U, 5U, 16U, 8U, 21U, 24U, 4U,
        15U, 23U, 19U, 13U, 12U, 2U, 20U, 14U, 22U, 9U, 6U, 1U
    };
    uint64_t bc[5];
    for (unsigned int round = 0U; round < 24U; ++round) {
        for (unsigned int i = 0U; i < 5U; ++i) {
            bc[i] = st[i] ^ st[i + 5U] ^ st[i + 10U] ^ st[i + 15U] ^ st[i + 20U];
        }
        for (unsigned int i = 0U; i < 5U; ++i) {
            const uint64_t t = bc[(i + 4U) % 5U] ^ rotl64(bc[(i + 1U) % 5U], 1U);
            for (unsigned int j = 0U; j < 25U; j += 5U) {
                st[j + i] ^= t;
            }
        }
        uint64_t t = st[1];
        for (unsigned int i = 0U; i < 24U; ++i) {
            const unsigned int j = piln[i];
            bc[0] = st[j];
            st[j] = rotl64(t, rot[i]);
            t = bc[0];
        }
        for (unsigned int j = 0U; j < 25U; j += 5U) {
            for (unsigned int i = 0U; i < 5U; ++i) {
                bc[i] = st[j + i];
            }
            for (unsigned int i = 0U; i < 5U; ++i) {
                st[j + i] ^= (~bc[(i + 1U) % 5U]) & bc[(i + 2U) % 5U];
            }
        }
        st[0] ^= kKeccakRC[round];
    }
}

QS_HD inline void sample_ntt_34(const uint8_t seed[34], int16_t out[256])
{
    uint64_t st[25];
    for (int i = 0; i < 25; ++i) st[i] = 0ULL;

    /* Absorb 34 bytes: 4 full 64-bit words (32 bytes) + 2 bytes + 0x1F + 0x80 at byte 167 */
    for (int w = 0; w < 4; ++w) {
        uint64_t v = 0ULL;
        for (int b = 0; b < 8; ++b) {
            v |= static_cast<uint64_t>(seed[w * 8 + b]) << (8 * b);
        }
        st[w] = v;
    }
    st[4] = static_cast<uint64_t>(seed[32]) |
            (static_cast<uint64_t>(seed[33]) << 8U) |
            (0x1FULL << 16U);
    st[20] ^= (0x80ULL << 56U); /* byte 167 = word 20, byte 7 */

    int j = 0;
    while (j < 256) {
        keccak_f1600(st);
        uint8_t buf[168];
        for (int w = 0; w < 21; ++w) {
            const uint64_t v = st[w];
            for (int b = 0; b < 8; ++b) {
                buf[w * 8 + b] = static_cast<uint8_t>(v >> (8 * b));
            }
        }
        for (int pos = 0; pos + 3 <= 168 && j < 256; pos += 3) {
            const uint16_t b0 = buf[pos];
            const uint16_t b1 = buf[pos + 1];
            const uint16_t b2 = buf[pos + 2];
            const uint16_t d1 = static_cast<uint16_t>(b0 | ((b1 & 0x0FU) << 8U));
            const uint16_t d2 = static_cast<uint16_t>((b1 >> 4U) | (b2 << 4U));
            if (d1 < 3329U) {
                out[j++] = static_cast<int16_t>(d1);
            }
            if (d2 < 3329U && j < 256) {
                out[j++] = static_cast<int16_t>(d2);
            }
        }
    }
}

} // namespace qs_stage3

#endif
