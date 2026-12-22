#include "qs_stage3.h"

#include <string.h>

static const uint64_t keccak_round_constants[24] = {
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

static const unsigned int keccak_rot[24] = {
    1U, 3U, 6U, 10U, 15U, 21U, 28U, 36U, 45U, 55U, 2U, 14U,
    27U, 41U, 56U, 8U, 25U, 43U, 62U, 18U, 39U, 61U, 20U, 44U
};

static const unsigned int keccak_piln[24] = {
    10U, 7U, 11U, 17U, 18U, 3U, 5U, 16U, 8U, 21U, 24U, 4U,
    15U, 23U, 19U, 13U, 12U, 2U, 20U, 14U, 22U, 9U, 6U, 1U
};

static uint64_t rotl64(uint64_t x, unsigned int n)
{
    return (n == 0U) ? x : ((x << n) | (x >> (64U - n)));
}

static uint64_t load64_le(const uint8_t *p)
{
    uint64_t v = 0;
    for (unsigned int i = 0U; i < 8U; ++i) {
        v |= ((uint64_t)p[i]) << (8U * i);
    }
    return v;
}

static void store64_le(uint8_t *p, uint64_t v)
{
    for (unsigned int i = 0U; i < 8U; ++i) {
        p[i] = (uint8_t)(v >> (8U * i));
    }
}

static void keccak_f1600(uint64_t st[25])
{
    uint64_t bc[5];
    for (unsigned int round = 0U; round < 24U; ++round) {
        /* Theta */
        for (unsigned int i = 0U; i < 5U; ++i) {
            bc[i] = st[i] ^ st[i + 5U] ^ st[i + 10U] ^ st[i + 15U] ^ st[i + 20U];
        }
        for (unsigned int i = 0U; i < 5U; ++i) {
            const uint64_t t = bc[(i + 4U) % 5U] ^ rotl64(bc[(i + 1U) % 5U], 1U);
            for (unsigned int j = 0U; j < 25U; j += 5U) {
                st[j + i] ^= t;
            }
        }
        /* Rho + Pi */
        uint64_t t = st[1];
        for (unsigned int i = 0U; i < 24U; ++i) {
            const unsigned int j = keccak_piln[i];
            bc[0] = st[j];
            st[j] = rotl64(t, keccak_rot[i]);
            t = bc[0];
        }
        /* Chi */
        for (unsigned int j = 0U; j < 25U; j += 5U) {
            for (unsigned int i = 0U; i < 5U; ++i) {
                bc[i] = st[j + i];
            }
            for (unsigned int i = 0U; i < 5U; ++i) {
                st[j + i] ^= (~bc[(i + 1U) % 5U]) & bc[(i + 2U) % 5U];
            }
        }
        /* Iota */
        st[0] ^= keccak_round_constants[round];
    }
}

static void xor_byte_into_state(uint64_t st[25], size_t byte_idx, uint8_t val)
{
    st[byte_idx >> 3U] ^= ((uint64_t)val) << (8U * (byte_idx & 7U));
}

static uint8_t read_byte_from_state(const uint64_t st[25], size_t byte_idx)
{
    return (uint8_t)(st[byte_idx >> 3U] >> (8U * (byte_idx & 7U)));
}

void qs_shake128_init(qs_shake128_ctx_t *ctx)
{
    if (ctx == NULL) return;
    memset(ctx->state, 0, sizeof(ctx->state));
    ctx->pos = 0U;
    ctx->finalized = 0;
}

void qs_shake128_absorb(qs_shake128_ctx_t *ctx, const uint8_t *input, size_t len)
{
    if (ctx == NULL || (input == NULL && len != 0U) || ctx->finalized) return;

    while (len > 0U) {
        if (ctx->pos == 0U && len >= QS_SHAKE128_RATE) {
            for (size_t i = 0U; i < QS_SHAKE128_RATE / 8U; ++i) {
                ctx->state[i] ^= load64_le(input + i * 8U);
            }
            keccak_f1600(ctx->state);
            input += QS_SHAKE128_RATE;
            len -= QS_SHAKE128_RATE;
        } else {
            xor_byte_into_state(ctx->state, ctx->pos, *input);
            ++input;
            --len;
            ++ctx->pos;
            if (ctx->pos == QS_SHAKE128_RATE) {
                keccak_f1600(ctx->state);
                ctx->pos = 0U;
            }
        }
    }
}

void qs_shake128_finalize(qs_shake128_ctx_t *ctx)
{
    if (ctx == NULL || ctx->finalized) return;
    xor_byte_into_state(ctx->state, ctx->pos, 0x1FU);
    xor_byte_into_state(ctx->state, QS_SHAKE128_RATE - 1U, 0x80U);
    keccak_f1600(ctx->state);
    ctx->pos = 0U;
    ctx->finalized = 1;
}

void qs_shake128_squeeze(qs_shake128_ctx_t *ctx, uint8_t *output, size_t len)
{
    if (ctx == NULL || (output == NULL && len != 0U)) return;
    if (!ctx->finalized) {
        qs_shake128_finalize(ctx);
    }

    while (len > 0U) {
        if (ctx->pos == QS_SHAKE128_RATE) {
            keccak_f1600(ctx->state);
            ctx->pos = 0U;
        }
        if (ctx->pos == 0U && len >= QS_SHAKE128_RATE) {
            for (size_t i = 0U; i < QS_SHAKE128_RATE / 8U; ++i) {
                store64_le(output + i * 8U, ctx->state[i]);
            }
            output += QS_SHAKE128_RATE;
            len -= QS_SHAKE128_RATE;
            ctx->pos = QS_SHAKE128_RATE;
        } else {
            *output++ = read_byte_from_state(ctx->state, ctx->pos++);
            --len;
        }
    }
}

void qs_shake128_once(const uint8_t *input, size_t in_len, uint8_t *output, size_t out_len)
{
    qs_shake128_ctx_t ctx;
    qs_shake128_init(&ctx);
    qs_shake128_absorb(&ctx, input, in_len);
    qs_shake128_finalize(&ctx);
    qs_shake128_squeeze(&ctx, output, out_len);
}
