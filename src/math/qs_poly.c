#include "qs_ntt.h"

#include "qs_math.h"
#include "qs_params.h"

#include <stddef.h>

int qs_poly_add(const qs_poly_t *left, const qs_poly_t *right, qs_poly_t *output)
{
    if (left == NULL || right == NULL || output == NULL) {
        return -1;
    }
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        output->coefficients[index] = (qs_coeff_t)qs_mod_add(
            left->coefficients[index], right->coefficients[index]);
    }
    return 0;
}

int qs_poly_sub(const qs_poly_t *left, const qs_poly_t *right, qs_poly_t *output)
{
    if (left == NULL || right == NULL || output == NULL) {
        return -1;
    }
    for (int index = 0; index < QS_POLY_DEGREE; ++index) {
        output->coefficients[index] = (qs_coeff_t)qs_mod_sub(
            left->coefficients[index], right->coefficients[index]);
    }
    return 0;
}

int qs_poly_mul(const qs_poly_t *left, const qs_poly_t *right, qs_poly_t *output)
{
    if (left == NULL || right == NULL || output == NULL) {
        return -1;
    }
    qs_poly_t left_ntt;
    qs_poly_t right_ntt;
    qs_poly_t product_ntt;
    if (qs_ntt_forward(left, &left_ntt) != 0 ||
        qs_ntt_forward(right, &right_ntt) != 0 ||
        qs_ntt_multiply(&left_ntt, &right_ntt, &product_ntt) != 0) {
        return -1;
    }
    return qs_ntt_inverse(&product_ntt, output);
}
