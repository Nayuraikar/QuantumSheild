#ifndef QS_MATVEC_H
#define QS_MATVEC_H

#include "qs_poly.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_MATVEC_MAX_K 4

typedef struct {
    int k;
    qs_poly_t matrix[QS_MATVEC_MAX_K][QS_MATVEC_MAX_K];
    qs_poly_t secret[QS_MATVEC_MAX_K];
    qs_poly_t error[QS_MATVEC_MAX_K];
} qs_matvec_key_t;

typedef struct {
    qs_poly_t value[QS_MATVEC_MAX_K];
} qs_matvec_result_t;

/* Deterministic benchmark input generator; not cryptographic sampling. */
int qs_matvec_generate(qs_matvec_key_t *keys, size_t key_count, int k,
                       uint64_t seed);
int qs_matvec_ntt(const qs_matvec_key_t *keys, size_t key_count,
                  qs_matvec_result_t *results);
int qs_matvec_schoolbook(const qs_matvec_key_t *keys, size_t key_count,
                         qs_matvec_result_t *results);
#ifdef QS_HAVE_OPENACC
int qs_matvec_openacc_available(void);
int qs_matvec_openacc(const qs_matvec_key_t *keys, size_t key_count,
                      qs_matvec_result_t *results, double *compute_ms,
                      double *transfer_ms, double *total_ms);
#endif
#ifdef QS_HAVE_OPENMP
int qs_matvec_ntt_openmp(const qs_matvec_key_t *keys, size_t key_count,
                         qs_matvec_result_t *results, int thread_count);
#endif
#ifdef QS_HAVE_MPI
int qs_matvec_ntt_mpi(int k, size_t key_count, uint64_t seed,
                      qs_matvec_result_t *root_results,
                      double *total_ms, double *compute_ms,
                      double *communication_ms);
#ifdef QS_HAVE_CUDA
int qs_matvec_ntt_mpi_cuda(int k, size_t key_count, uint64_t seed,
                           qs_matvec_result_t *root_results,
                           double *total_ms, double *compute_ms,
                           double *communication_ms, double *cuda_runtime_ms,
                           double *mpi_control_ms);
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif
