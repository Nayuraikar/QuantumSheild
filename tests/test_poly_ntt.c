#include "qs_math.h"
#include "qs_ntt.h"
#include "qs_params.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int check_coefficient(const char *name, int index, int32_t actual, int32_t expected)
{
    if (actual != expected) {
        fprintf(stderr, "%s[%d]: got %" PRId32 ", expected %" PRId32 "\n",
                name, index, actual, expected);
        return 1;
    }
    return 0;
}

static int check_poly(const char *name, const qs_poly_t *actual,
                      const qs_poly_t *expected)
{
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        if (actual->coefficients[index] != expected->coefficients[index]) {
            return check_coefficient(name, index, actual->coefficients[index],
                                     expected->coefficients[index]);
        }
    }
    return 0;
}

static int32_t canonical(int64_t value)
{
    int64_t result = value % QS_MODULUS;
    if (result < 0) {
        result += QS_MODULUS;
    }
    return (int32_t)result;
}

/* Independent schoolbook oracle for the quotient X^256 = -1. */
static void schoolbook_negacyclic(const qs_poly_t *left, const qs_poly_t *right,
                                  qs_poly_t *output)
{
    int64_t accumulators[QS_POLY_DEGREE] = {0};
    for (int left_index = 0; left_index < QS_POLY_DEGREE; ++left_index) {
        const int64_t left_value = canonical(left->coefficients[left_index]);
        for (int right_index = 0; right_index < QS_POLY_DEGREE; ++right_index) {
            const int degree = left_index + right_index;
            const int64_t product = left_value * canonical(right->coefficients[right_index]);
            if (degree < QS_POLY_DEGREE) {
                accumulators[degree] += product;
            } else {
                accumulators[degree - QS_POLY_DEGREE] -= product;
            }
        }
    }
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        output->coefficients[index] = (qs_coeff_t)canonical(accumulators[index]);
    }
}

int main(void)
{
    int failures = 0;
    qs_poly_t left;
    qs_poly_t right;
    qs_poly_t result;
    qs_poly_t expected;

    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        left.coefficients[index] = (qs_coeff_t)(index % QS_MODULUS);
        right.coefficients[index] = (qs_coeff_t)(QS_MODULUS - 1 - (index % QS_MODULUS));
    }
    left.coefficients[0] = INT16_MIN;
    left.coefficients[1] = INT16_MAX;
    right.coefficients[0] = -1;
    right.coefficients[1] = QS_MODULUS;

    failures += (qs_poly_add(&left, &right, &result) != 0);
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        failures += check_coefficient("poly add", index, result.coefficients[index],
            canonical((int64_t)left.coefficients[index] + right.coefficients[index]));
    }
    failures += (qs_poly_sub(&left, &right, &result) != 0);
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        failures += check_coefficient("poly sub", index, result.coefficients[index],
            canonical((int64_t)left.coefficients[index] - right.coefficients[index]));
    }

    /* Transform convention references: 1 maps to (1,0) in every quadratic slot;
       X^2 maps to the FIPS 203 Appendix A base-case gamma values. */
    qs_poly_t monomial;
    qs_poly_t transformed;
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        monomial.coefficients[index] = 0;
    }
    monomial.coefficients[0] = 1;
    failures += (qs_ntt_forward(&monomial, &transformed) != 0);
    for (int index = 0; index < QS_POLY_DEGREE / 2; ++index) {
        failures += check_coefficient("NTT constant", 2 * index,
                                      transformed.coefficients[2 * index], 1);
        failures += check_coefficient("NTT constant", 2 * index + 1,
                                      transformed.coefficients[2 * index + 1], 0);
    }

    monomial.coefficients[0] = 0;
    monomial.coefficients[2] = 1;
    failures += (qs_ntt_forward(&monomial, &transformed) != 0);
    const int32_t known_gamma[] = {17, 3312, 2761, 568, 583, 2746, 2649, 680};
    for (int index = 0; index < 8; ++index) {
        failures += check_coefficient("NTT X^2 gamma", 2 * index,
                                      transformed.coefficients[2 * index], known_gamma[index]);
        failures += check_coefficient("NTT X^2 gamma", 2 * index + 1,
                                      transformed.coefficients[2 * index + 1], 0);
    }

    /* Full inverse consistency including signed and boundary representatives. */
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        left.coefficients[index] = (qs_coeff_t)((index * 127) % 65536 - 32768);
    }
    failures += (qs_ntt_forward(&left, &transformed) != 0);
    failures += (qs_ntt_inverse(&transformed, &result) != 0);
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        failures += check_coefficient("NTT round trip", index, result.coefficients[index],
                                      canonical(left.coefficients[index]));
    }

    /* BaseCaseMultiply checks arithmetic in X^2 - gamma, not scalar pointwise product. */
    qs_coeff_t c0 = 0;
    qs_coeff_t c1 = 0;
    failures += (qs_ntt_base_multiply(2, 3, 5, 7, 11, &c0, &c1) != 0);
    failures += check_coefficient("base multiply c0", 0, c0, 241);
    failures += check_coefficient("base multiply c1", 0, c1, 29);

    /* Product is compared to the independently derived negacyclic convolution. */
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        left.coefficients[index] = (qs_coeff_t)((index * 19 + 7) % QS_MODULUS);
        right.coefficients[index] = (qs_coeff_t)((index * 31 + 3) % QS_MODULUS);
    }
    schoolbook_negacyclic(&left, &right, &expected);
    failures += (qs_poly_mul(&left, &right, &result) != 0);
    failures += check_poly("ML-KEM negacyclic product", &result, &expected);

    /* X^255 * X = -1 in Z_q[X]/(X^256 + 1). */
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        left.coefficients[index] = 0;
        right.coefficients[index] = 0;
    }
    left.coefficients[QS_POLY_DEGREE - 1] = 1;
    right.coefficients[1] = 1;
    failures += (qs_poly_mul(&left, &right, &result) != 0);
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        failures += check_coefficient("negacyclic boundary", index,
                                      result.coefficients[index], index == 0 ? QS_MODULUS - 1 : 0);
    }

    if (failures != 0) {
        fprintf(stderr, "%d polynomial/NTT check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    puts("All polynomial and NTT checks passed.");
    return EXIT_SUCCESS;
}
