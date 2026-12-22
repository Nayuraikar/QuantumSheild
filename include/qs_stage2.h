#ifndef QS_STAGE2_H
#define QS_STAGE2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QS_RED_MOD_Q = 0,
    QS_RED_BARRETT = 1,
    QS_RED_MONTGOMERY = 2
} qs_reduction_mode_t;

/* Valid input and output ranges for each reducer. */
#define QS_BARRETT_MIN_INPUT (-67108863LL)
#define QS_BARRETT_MAX_INPUT (67108863LL)
#define QS_MONT_MIN_INPUT 0U
#define QS_MONT_MAX_INPUT (3329U * 65536U - 1U)

/* Host-callable CUDA wrappers for Stage 2 reduction verification (returns 0 on success). */
int qs_cuda_test_reductions_chunk(qs_reduction_mode_t mode,
                                  const int64_t *inputs,
                                  int32_t *outputs,
                                  size_t count);

#ifdef __cplusplus
}
#endif

#endif
