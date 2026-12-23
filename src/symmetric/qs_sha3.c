#include "qs_mlkem_ek.h"

#include <string.h>

static const uint64_t sha3_rc[24] = {
    UINT64_C(0x0000000000000001), UINT64_C(0x0000000000008082),
    UINT64_C(0x800000000000808a), UINT64_C(0x8000000080008000),
    UINT64_C(0x000000000000808b), UINT64_C(0x0000000080000001),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008009),
    UINT64_C(0x000000000000008a), UINT64_C(0x0000000000000088),
    UINT64_C(0x0000000080008009), UINT64_C(0x000000008000000a),
    UINT64_C(0x000000008000808b), UINT64_C(0x800000000000008b),
    UINT64_C(0x8000000000008089), UINT64_C(0x8000000000008003),
    UINT64_C(0x8000000000008002), UINT64_C(0x8000000000000080),
    UINT64_C(0x000000000000800a), UINT64_C(0x800000008000000a),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008080),
    UINT64_C(0x0000000080000001), UINT64_C(0x8000000080008008)
};

static const unsigned int sha3_rot[24] = {
    1U, 3U, 6U, 10U, 15U, 21U, 28U, 36U, 45U, 55U, 2U, 14U,
    27U, 41U, 56U, 8U, 25U, 43U, 62U, 18U, 39U, 61U, 20U, 44U
};

static const unsigned int sha3_piln[24] = {
    10U, 7U, 11U, 17U, 18U, 3U, 5U, 16U, 8U, 21U, 24U, 4U,
    15U, 23U, 19U, 13U, 12U, 2U, 20U, 14U, 22U, 9U, 6U, 1U
};

static uint64_t rotl64(uint64_t x, unsigned int n)
{
    return (n == 0U) ? x : ((x << n) | (x >> (64U - n)));
}

static void keccak_f1600(uint64_t st[25])
{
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
            const unsigned int j = sha3_piln[i];
            bc[0] = st[j];
            st[j] = rotl64(t, sha3_rot[i]);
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
        st[0] ^= sha3_rc[round];
    }
}

static void keccak_sponge(const uint8_t *input, size_t in_len,
                          size_t rate, uint8_t domain_sep,
                          uint8_t *output, size_t out_len)
{
    uint64_t st[25];
    memset(st, 0, sizeof(st));

    size_t pos = 0U;
    for (size_t i = 0U; i < in_len; ++i) {
        st[pos >> 3U] ^= ((uint64_t)input[i]) << (8U * (pos & 7U));
        ++pos;
        if (pos == rate) {
            keccak_f1600(st);
            pos = 0U;
        }
    }
    st[pos >> 3U] ^= ((uint64_t)domain_sep) << (8U * (pos & 7U));
    st[(rate - 1U) >> 3U] ^= UINT64_C(0x80) << (8U * ((rate - 1U) & 7U));
    keccak_f1600(st);

    size_t out_pos = 0U;
    while (out_pos < out_len) {
        for (size_t i = 0U; i < rate && out_pos < out_len; ++i) {
            output[out_pos++] = (uint8_t)(st[i >> 3U] >> (8U * (i & 7U)));
        }
        if (out_pos < out_len) {
            keccak_f1600(st);
        }
    }
}

void qs_sha3_512(const uint8_t *input, size_t in_len, uint8_t output[64])
{
    keccak_sponge(input, in_len, 72U, 0x06U, output, 64U);
}

void qs_shake256(const uint8_t *input, size_t in_len, uint8_t *output, size_t out_len)
{
    keccak_sponge(input, in_len, 136U, 0x1FU, output, out_len);
}
