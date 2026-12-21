#include "qs_ntt.h"

#include "qs_math.h"
#include "qs_params.h"

#include <stddef.h>

/* FIPS 203 uses zeta=17 and seven-bit bit-reversed powers for its twiddles. */
static unsigned int bit_reverse_7(unsigned int value)
{
    unsigned int reversed = 0U;
    for (unsigned int bit = 0U; bit < 7U; ++bit) {
        reversed = (reversed << 1U) | (value & 1U);
        value >>= 1U;
    }
    return reversed;
}

static int32_t modular_power(int32_t base, unsigned int exponent)
{
    int32_t result = 1;
    int32_t factor = base;
    while (exponent != 0U) {
        if ((exponent & 1U) != 0U) {
            result = qs_mod_mul(result, factor);
        }
        factor = qs_mod_mul(factor, factor);
        exponent >>= 1U;
    }
    return result;
}

static int32_t ntt_twiddle(unsigned int index)
{
    return modular_power(17, bit_reverse_7(index));
}

static int32_t ntt_base_gamma(unsigned int index)
{
    return modular_power(17, 2U * bit_reverse_7(index) + 1U);
}

int qs_ntt_forward(const qs_poly_t *input, qs_poly_t *output)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        output->coefficients[index] = (qs_coeff_t)qs_mod_reduce(input->coefficients[index]);
    }

    unsigned int twiddle_index = 1U;
    for (int length = QS_POLY_DEGREE / 2; length >= 2; length /= 2) {
        for (int start = 0; start < QS_POLY_DEGREE; start += 2 * length) {
            const int32_t zeta = ntt_twiddle(twiddle_index++);
            for (int offset = 0; offset < length; ++offset) {
                const int lower = start + offset;
                const int upper = lower + length;
                const int32_t product = qs_mod_mul(
                    zeta, output->coefficients[upper]);
                const int32_t lower_value = output->coefficients[lower];
                output->coefficients[upper] = (qs_coeff_t)qs_mod_sub(lower_value, product);
                output->coefficients[lower] = (qs_coeff_t)qs_mod_add(lower_value, product);
            }
        }
    }
    return 0;
}

int qs_ntt_inverse(const qs_poly_t *input, qs_poly_t *output)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        output->coefficients[index] = (qs_coeff_t)qs_mod_reduce(input->coefficients[index]);
    }

    int twiddle_index = 127;
    for (int length = 2; length <= QS_POLY_DEGREE / 2; length *= 2) {
        for (int start = 0; start < QS_POLY_DEGREE; start += 2 * length) {
            const int32_t zeta = ntt_twiddle((unsigned int)twiddle_index--);
            for (int offset = 0; offset < length; ++offset) {
                const int lower = start + offset;
                const int upper = lower + length;
                const int32_t lower_value = output->coefficients[lower];
                const int32_t upper_value = output->coefficients[upper];
                output->coefficients[lower] = (qs_coeff_t)qs_mod_add(lower_value, upper_value);
                output->coefficients[upper] = (qs_coeff_t)qs_mod_mul(
                    zeta, qs_mod_sub(upper_value, lower_value));
            }
        }
    }

    /* FIPS 203 scales by 128^-1 mod q = 3303 (not 256^-1). */
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        output->coefficients[index] = (qs_coeff_t)qs_mod_mul(
            output->coefficients[index], 3303);
    }
    return 0;
}

int qs_ntt_base_multiply(int64_t a0, int64_t a1, int64_t b0, int64_t b1,
                         int64_t gamma, qs_coeff_t *c0, qs_coeff_t *c1)
{
    if (c0 == NULL || c1 == NULL) {
        return -1;
    }
    const int32_t result0 = qs_mod_add(
        qs_mod_mul(a0, b0), qs_mod_mul(qs_mod_mul(a1, b1), gamma));
    const int32_t result1 = qs_mod_add(qs_mod_mul(a0, b1), qs_mod_mul(a1, b0));
    *c0 = (qs_coeff_t)result0;
    *c1 = (qs_coeff_t)result1;
    return 0;
}

int qs_ntt_multiply(const qs_poly_t *left, const qs_poly_t *right,
                    qs_poly_t *output)
{
    if (left == NULL || right == NULL || output == NULL) {
        return -1;
    }
    qs_poly_t product;
    for (unsigned int index = 0U; index < QS_POLY_DEGREE / 2U; ++index) {
        const unsigned int coefficient = 2U * index;
        if (qs_ntt_base_multiply(left->coefficients[coefficient],
                                 left->coefficients[coefficient + 1U],
                                 right->coefficients[coefficient],
                                 right->coefficients[coefficient + 1U],
                                 ntt_base_gamma(index),
                                 &product.coefficients[coefficient],
                                 &product.coefficients[coefficient + 1U]) != 0) {
            return -1;
        }
    }
    *output = product;
    return 0;
}
