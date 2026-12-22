#include "qs_stage3.h"

#include "qs_math.h"
#include "qs_ntt.h"
#include "qs_params.h"

int qs_sample_ntt(const uint8_t seed[34], qs_poly_t *output)
{
    if (seed == NULL || output == NULL) {
        return -1;
    }

    qs_shake128_ctx_t ctx;
    qs_shake128_init(&ctx);
    qs_shake128_absorb(&ctx, seed, 34U);
    qs_shake128_finalize(&ctx);

    uint8_t buf[QS_SHAKE128_RATE];
    size_t j = 0U;
    while (j < QS_POLY_DEGREE) {
        qs_shake128_squeeze(&ctx, buf, QS_SHAKE128_RATE);
        for (size_t pos = 0U; pos + 3U <= QS_SHAKE128_RATE && j < QS_POLY_DEGREE; pos += 3U) {
            const uint16_t b0 = buf[pos];
            const uint16_t b1 = buf[pos + 1U];
            const uint16_t b2 = buf[pos + 2U];
            const uint16_t d1 = (uint16_t)(b0 | ((b1 & 0x0FU) << 8U));
            const uint16_t d2 = (uint16_t)((b1 >> 4U) | (b2 << 4U));
            if (d1 < QS_MODULUS) {
                output->coefficients[j++] = (qs_coeff_t)d1;
            }
            if (d2 < QS_MODULUS && j < QS_POLY_DEGREE) {
                output->coefficients[j++] = (qs_coeff_t)d2;
            }
        }
    }
    return 0;
}

int qs_generate_matrix_a_cpu(const uint8_t rho[32], int k,
                             qs_poly_t matrix[QS_MATVEC_MAX_K][QS_MATVEC_MAX_K])
{
    if (rho == NULL || matrix == NULL || k < 2 || k > QS_MATVEC_MAX_K) {
        return -1;
    }
    uint8_t seed[34];
    for (int i = 0; i < 32; ++i) {
        seed[i] = rho[i];
    }
    for (int row = 0; row < k; ++row) {
        for (int col = 0; col < k; ++col) {
            seed[32] = (uint8_t)col; /* j */
            seed[33] = (uint8_t)row; /* i */
            if (qs_sample_ntt(seed, &matrix[row][col]) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static uint64_t next_xorshift64(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

int qs_matvec_ntt_domain_generate(qs_matvec_ntt_domain_key_t *keys,
                                  size_t key_count, int k, uint64_t seed)
{
    if ((keys == NULL && key_count != 0U) || k < 2 || k > QS_MATVEC_MAX_K) {
        return -1;
    }
    for (size_t key = 0U; key < key_count; ++key) {
        uint64_t st = seed ^ (UINT64_C(0x9e3779b97f4a7c15) * (key + 1U));
        if (st == 0U) st = UINT64_C(0x2545f4914f6cdd1d);
        keys[key].k = k;
        for (int b = 0; b < 32; b += 8) {
            const uint64_t w = next_xorshift64(&st);
            for (int j = 0; j < 8; ++j) {
                keys[key].rho[b + j] = (uint8_t)(w >> (8 * j));
            }
        }
        for (int row = 0; row < k; ++row) {
            for (int c = 0; c < QS_POLY_DEGREE; ++c) {
                keys[key].secret[row].coefficients[c] =
                    (qs_coeff_t)(next_xorshift64(&st) % QS_MODULUS);
                keys[key].error[row].coefficients[c] =
                    (qs_coeff_t)(next_xorshift64(&st) % QS_MODULUS);
            }
        }
    }
    return 0;
}

int qs_matvec_ntt_domain_cpu(const qs_matvec_ntt_domain_key_t *keys,
                             size_t key_count, qs_matvec_result_t *results)
{
    if ((keys == NULL || results == NULL) && key_count != 0U) {
        return -1;
    }
    for (size_t key = 0U; key < key_count; ++key) {
        const int k = keys[key].k;
        if (k < 2 || k > QS_MATVEC_MAX_K) {
            return -1;
        }
        qs_poly_t a_ntt[QS_MATVEC_MAX_K][QS_MATVEC_MAX_K];
        qs_poly_t s_ntt[QS_MATVEC_MAX_K];
        qs_poly_t e_ntt[QS_MATVEC_MAX_K];

        if (qs_generate_matrix_a_cpu(keys[key].rho, k, a_ntt) != 0) {
            return -1;
        }
        for (int col = 0; col < k; ++col) {
            if (qs_ntt_forward(&keys[key].secret[col], &s_ntt[col]) != 0) {
                return -1;
            }
        }
        for (int row = 0; row < k; ++row) {
            if (qs_ntt_forward(&keys[key].error[row], &e_ntt[row]) != 0) {
                return -1;
            }
            results[key].value[row] = e_ntt[row];
            for (int col = 0; col < k; ++col) {
                qs_poly_t prod_ntt;
                if (qs_ntt_multiply(&a_ntt[row][col], &s_ntt[col], &prod_ntt) != 0 ||
                    qs_poly_add(&results[key].value[row], &prod_ntt,
                                &results[key].value[row]) != 0) {
                    return -1;
                }
            }
        }
    }
    return 0;
}
