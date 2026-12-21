#ifndef QS_NTT_H
#define QS_NTT_H

#include "qs_poly.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Forward and inverse FIPS 203 transforms; inputs and outputs may alias. */
int qs_ntt_forward(const qs_poly_t *input, qs_poly_t *output);
int qs_ntt_inverse(const qs_poly_t *input, qs_poly_t *output);

/* Multiply degree-one residues modulo X^2 - gamma, coefficient-wise mod 3329. */
int qs_ntt_base_multiply(int64_t a0, int64_t a1, int64_t b0, int64_t b1,
                         int64_t gamma, qs_coeff_t *c0, qs_coeff_t *c1);

/* Multiply two ML-KEM NTT representations in the product ring T_q. */
int qs_ntt_multiply(const qs_poly_t *left, const qs_poly_t *right,
                    qs_poly_t *output);

#ifdef __cplusplus
}
#endif

#endif
