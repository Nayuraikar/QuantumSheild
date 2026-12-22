#ifndef QS_STAGE1_NTT_MAPPINGS_DETAIL_CUH
#define QS_STAGE1_NTT_MAPPINGS_DETAIL_CUH

#include "../stage2/reductions.cuh"
#include "qs_matvec.h"
#include "qs_poly.h"
#include "qs_stage1.h"

#include <stdint.h>

namespace qs_stage1 {

QS_HD inline unsigned int bit_reverse_7(unsigned int value)
{
    unsigned int reversed = 0U;
    for (unsigned int bit = 0U; bit < 7U; ++bit) {
        reversed = (reversed << 1U) | (value & 1U);
        value >>= 1U;
    }
    return reversed;
}

QS_HD inline int32_t red_reduce(int32_t value, int reduction)
{
    if (reduction == QS_RED_BARRETT) {
        return qs_stage2::barrett_reduce(value);
    }
    if (reduction == QS_RED_MONTGOMERY) {
        return qs_stage2::mod_q_reduce(value);
    }
    return qs_stage2::mod_q_reduce(value);
}

QS_HD inline int32_t red_to_domain(int32_t value, int reduction)
{
    if (reduction == QS_RED_BARRETT) {
        return qs_stage2::barrett_reduce(value);
    }
    if (reduction == QS_RED_MONTGOMERY) {
        return qs_stage2::to_mont(value);
    }
    return qs_stage2::mod_q_reduce(value);
}

QS_HD inline int32_t red_from_domain(int32_t value, int reduction)
{
    if (reduction == QS_RED_MONTGOMERY) {
        return qs_stage2::from_mont(value);
    }
    return value;
}

QS_HD inline int32_t red_add(int32_t left, int32_t right, int reduction)
{
    if (reduction == QS_RED_BARRETT) {
        return qs_stage2::barrett_add(left, right);
    }
    if (reduction == QS_RED_MONTGOMERY) {
        return qs_stage2::mont_add(left, right);
    }
    return qs_stage2::mod_q_add(left, right);
}

QS_HD inline int32_t red_sub(int32_t left, int32_t right, int reduction)
{
    if (reduction == QS_RED_BARRETT) {
        return qs_stage2::barrett_sub(left, right);
    }
    if (reduction == QS_RED_MONTGOMERY) {
        return qs_stage2::mont_sub(left, right);
    }
    return qs_stage2::mod_q_sub(left, right);
}

QS_HD inline int32_t red_mul(int32_t left, int32_t right, int reduction)
{
    if (reduction == QS_RED_BARRETT) {
        return qs_stage2::barrett_mul(left, right);
    }
    if (reduction == QS_RED_MONTGOMERY) {
        return qs_stage2::mont_mul(left, right);
    }
    return qs_stage2::mod_q_mul(left, right);
}

/* Same twiddle computation method as baseline: modular_power(17, bit_reverse_7(idx))
 * recomputed per butterfly/pair, using the selected reduction mode. */
QS_HD inline int32_t modular_power_domain(int32_t base_canon, unsigned int exponent, int reduction)
{
    int32_t result = red_to_domain(1, reduction);
    int32_t factor = red_to_domain(base_canon, reduction);
    while (exponent != 0U) {
        if ((exponent & 1U) != 0U) {
            result = red_mul(result, factor, reduction);
        }
        factor = red_mul(factor, factor, reduction);
        exponent >>= 1U;
    }
    return result;
}

QS_HD inline void forward_butterfly(int16_t *poly, int butterfly, int length,
                                    unsigned int twiddle_base, int reduction)
{
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const int lower = start + offset;
    const int upper = lower + length;
    const unsigned int twiddle_index = twiddle_base + static_cast<unsigned int>(group);
    const int32_t zeta = modular_power_domain(17, bit_reverse_7(twiddle_index), reduction);
    const int32_t lo = poly[lower];
    const int32_t hi = poly[upper];
    const int32_t prod = red_mul(zeta, hi, reduction);
    poly[upper] = static_cast<int16_t>(red_sub(lo, prod, reduction));
    poly[lower] = static_cast<int16_t>(red_add(lo, prod, reduction));
}

QS_HD inline void inverse_butterfly(int16_t *poly, int butterfly, int length,
                                    unsigned int twiddle_index, int reduction)
{
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const int lower = start + offset;
    const int upper = lower + length;
    const unsigned int index = twiddle_index - static_cast<unsigned int>(group);
    const int32_t zeta = modular_power_domain(17, bit_reverse_7(index), reduction);
    const int32_t lo = poly[lower];
    const int32_t hi = poly[upper];
    poly[lower] = static_cast<int16_t>(red_add(lo, hi, reduction));
    poly[upper] = static_cast<int16_t>(red_mul(zeta, red_sub(hi, lo, reduction), reduction));
}

QS_HD inline void base_mul_pair(const int16_t *left, const int16_t *right, int16_t *out,
                                unsigned int component, int reduction, bool inputs_in_domain)
{
    const unsigned int coeff = 2U * component;
    const int32_t gamma = modular_power_domain(17, 2U * bit_reverse_7(component) + 1U, reduction);
    const int32_t a0 = inputs_in_domain ? static_cast<int32_t>(left[coeff])
                                        : red_to_domain(left[coeff], reduction);
    const int32_t a1 = inputs_in_domain ? static_cast<int32_t>(left[coeff + 1U])
                                        : red_to_domain(left[coeff + 1U], reduction);
    const int32_t b0 = inputs_in_domain ? static_cast<int32_t>(right[coeff])
                                        : red_to_domain(right[coeff], reduction);
    const int32_t b1 = inputs_in_domain ? static_cast<int32_t>(right[coeff + 1U])
                                        : red_to_domain(right[coeff + 1U], reduction);
    const int32_t c0 = red_add(red_mul(a0, b0, reduction),
                               red_mul(red_mul(a1, b1, reduction), gamma, reduction),
                               reduction);
    const int32_t c1 = red_add(red_mul(a0, b1, reduction),
                               red_mul(a1, b0, reduction),
                               reduction);
    out[coeff] = static_cast<int16_t>(inputs_in_domain ? c0 : red_from_domain(c0, reduction));
    out[coeff + 1U] = static_cast<int16_t>(inputs_in_domain ? c1 : red_from_domain(c1, reduction));
}

QS_HD inline void ntt_forward_poly_seq(const int16_t *in, int16_t *out, int reduction,
                                       bool keep_domain)
{
    for (int i = 0; i < 256; ++i) {
        out[i] = static_cast<int16_t>(red_to_domain(in[i], reduction));
    }
    unsigned int twiddle_base = 1U;
    for (int length = 128; length >= 2; length /= 2) {
        for (int b = 0; b < 128; ++b) {
            forward_butterfly(out, b, length, twiddle_base, reduction);
        }
        twiddle_base += static_cast<unsigned int>(256 / (2 * length));
    }
    if (!keep_domain && reduction == QS_RED_MONTGOMERY) {
        for (int i = 0; i < 256; ++i) {
            out[i] = static_cast<int16_t>(red_from_domain(out[i], reduction));
        }
    }
}

QS_HD inline void ntt_inverse_poly_seq(const int16_t *in, int16_t *out, int reduction,
                                       bool inputs_in_domain)
{
    for (int i = 0; i < 256; ++i) {
        out[i] = inputs_in_domain ? in[i]
                                  : static_cast<int16_t>(red_to_domain(in[i], reduction));
    }
    unsigned int twiddle_index = 127U;
    for (int length = 2; length <= 128; length *= 2) {
        for (int b = 0; b < 128; ++b) {
            inverse_butterfly(out, b, length, twiddle_index, reduction);
        }
        twiddle_index -= static_cast<unsigned int>(256 / (2 * length));
    }
    const int32_t inv_n = red_to_domain(3303, reduction);
    for (int i = 0; i < 256; ++i) {
        const int32_t scaled = red_mul(out[i], inv_n, reduction);
        out[i] = static_cast<int16_t>(red_from_domain(scaled, reduction));
    }
}

QS_HD inline void base_mul_poly_seq(const int16_t *left, const int16_t *right, int16_t *out,
                                    int reduction, bool inputs_in_domain)
{
    for (unsigned int c = 0U; c < 128U; ++c) {
        base_mul_pair(left, right, out, c, reduction, inputs_in_domain);
    }
}

QS_HD inline void matvec_per_key_seq(const qs_matvec_key_t &key, qs_matvec_result_t &result,
                                     int reduction)
{
    int16_t s_ntt[QS_MATVEC_MAX_K][256];
    int16_t a_ntt[256];
    int16_t prod_ntt[256];
    int16_t prod[256];
    const int k = key.k;

    for (int col = 0; col < k; ++col) {
        ntt_forward_poly_seq(key.secret[col].coefficients, s_ntt[col], reduction, true);
    }
    for (int row = 0; row < k; ++row) {
        for (int i = 0; i < 256; ++i) {
            result.value[row].coefficients[i] =
                static_cast<qs_coeff_t>(qs_stage2::mod_q_reduce(key.error[row].coefficients[i]));
        }
        for (int col = 0; col < k; ++col) {
            ntt_forward_poly_seq(key.matrix[row][col].coefficients, a_ntt, reduction, true);
            base_mul_poly_seq(a_ntt, s_ntt[col], prod_ntt, reduction, true);
            ntt_inverse_poly_seq(prod_ntt, prod, reduction, true);
            for (int i = 0; i < 256; ++i) {
                result.value[row].coefficients[i] = static_cast<qs_coeff_t>(
                    qs_stage2::mod_q_add(result.value[row].coefficients[i], prod[i]));
            }
        }
    }
}

} // namespace qs_stage1

#endif
