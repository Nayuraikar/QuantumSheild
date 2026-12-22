#ifndef QS_CUDA_H
#define QS_CUDA_H

#include "qs_poly.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QS_CUDA_MOD_REDUCE = 0,
    QS_CUDA_MOD_ADD = 1,
    QS_CUDA_MOD_SUB = 2,
    QS_CUDA_MOD_MUL = 3
} qs_cuda_mod_operation_t;

/* Host APIs return 0 on success and -1 on CUDA/runtime/argument failure. */
int qs_cuda_device_count(int *count);
int qs_cuda_modular(qs_cuda_mod_operation_t operation,
                    const int64_t *left, const int64_t *right,
                    int32_t *output, size_t count);
int qs_cuda_poly_reduce(const qs_poly_t *input, qs_poly_t *output);
int qs_cuda_poly_add(const qs_poly_t *left, const qs_poly_t *right,
                     qs_poly_t *output);
int qs_cuda_poly_sub(const qs_poly_t *left, const qs_poly_t *right,
                     qs_poly_t *output);
int qs_cuda_ntt_forward(const qs_poly_t *input, qs_poly_t *output);
int qs_cuda_ntt_inverse(const qs_poly_t *input, qs_poly_t *output);
/* Batch APIs use contiguous arrays of batch_count qs_poly_t values. */
int qs_cuda_ntt_forward_batch(const qs_poly_t *input, qs_poly_t *output,
                              size_t batch_count);
int qs_cuda_ntt_inverse_batch(const qs_poly_t *input, qs_poly_t *output,
                              size_t batch_count);
/* Multiply the 128 quadratic components of two NTT representations. */
int qs_cuda_ntt_multiply(const qs_poly_t *left, const qs_poly_t *right,
                         qs_poly_t *output);
int qs_cuda_poly_mul(const qs_poly_t *left, const qs_poly_t *right,
                     qs_poly_t *output);
/* Multiply corresponding entries in contiguous input/output arrays. */
int qs_cuda_poly_mul_batch(const qs_poly_t *left, const qs_poly_t *right,
                           qs_poly_t *output, size_t batch_count);

#ifdef __cplusplus
}
#endif

#endif
