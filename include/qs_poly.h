#ifndef QS_POLY_H
#define QS_POLY_H

#include "qs_types.h"
#include "qs_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Coefficient arrays represent Z_3329[X]/(X^256 + 1); outputs are canonical. */
typedef struct {
    qs_coeff_t coefficients[QS_POLY_DEGREE];
} qs_poly_t;

/* Return 0 on success and -1 when an input/output pointer is null. */
int qs_poly_add(const qs_poly_t *left, const qs_poly_t *right, qs_poly_t *output);
int qs_poly_sub(const qs_poly_t *left, const qs_poly_t *right, qs_poly_t *output);

/* Negacyclic product in Z_3329[X]/(X^256 + 1), computed through the ML-KEM NTT. */
int qs_poly_mul(const qs_poly_t *left, const qs_poly_t *right, qs_poly_t *output);

#ifdef __cplusplus
}
#endif

#endif
