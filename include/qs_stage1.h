#ifndef QS_STAGE1_H
#define QS_STAGE1_H

#include "qs_matvec.h"
#include "qs_poly.h"
#include "qs_stage2.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QS_MAP_PER_KEY = 0,
    QS_MAP_PER_POLY = 1,
    QS_MAP_PER_BUTTERFLY_SMEM = 2
} qs_mapping_mode_t;

typedef struct {
    double transfer_ms;
    double compute_ms;
    double end_to_end_ms;
} qs_stage1_timing_t;

int qs_cuda_ntt_forward_mapping(const qs_poly_t *input, qs_poly_t *output,
                                size_t batch_count, qs_mapping_mode_t mapping,
                                qs_reduction_mode_t reduction);

int qs_cuda_ntt_inverse_mapping(const qs_poly_t *input, qs_poly_t *output,
                                size_t batch_count, qs_mapping_mode_t mapping,
                                qs_reduction_mode_t reduction);

int qs_cuda_matvec_mapping(const qs_matvec_key_t *keys, size_t key_count,
                           qs_matvec_result_t *results,
                           qs_mapping_mode_t mapping,
                           qs_reduction_mode_t reduction,
                           qs_stage1_timing_t *timing);

#ifdef __cplusplus
}
#endif

#endif
