#ifndef QS_STAGE3_H
#define QS_STAGE3_H

#include "qs_matvec.h"
#include "qs_poly.h"
#include "qs_stage1.h"
#include "qs_stage2.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_SHAKE128_RATE 168U

typedef struct {
    uint64_t state[25];
    size_t pos;
    int finalized;
} qs_shake128_ctx_t;

typedef struct {
    int k;
    uint8_t rho[32];
    qs_poly_t secret[QS_MATVEC_MAX_K];
    qs_poly_t error[QS_MATVEC_MAX_K];
} qs_matvec_ntt_domain_key_t;

typedef struct {
    double generation_ms;
    double transfer_ms;
    double compute_ms;
    double end_to_end_ms;
} qs_stage3_timing_t;

/* Serial C SHAKE128 (FIPS 202, rate = 168 bytes). */
void qs_shake128_init(qs_shake128_ctx_t *ctx);
void qs_shake128_absorb(qs_shake128_ctx_t *ctx, const uint8_t *input, size_t len);
void qs_shake128_finalize(qs_shake128_ctx_t *ctx);
void qs_shake128_squeeze(qs_shake128_ctx_t *ctx, uint8_t *output, size_t len);
void qs_shake128_once(const uint8_t *input, size_t in_len, uint8_t *output, size_t out_len);

/* FIPS 203 SampleNTT with 34-byte seed (rho || j || i for A[i][j]). */
int qs_sample_ntt(const uint8_t seed[34], qs_poly_t *output);

/* Generate k x k matrix A in NTT domain (A[i][j] = SampleNTT(rho || j || i)). */
int qs_generate_matrix_a_cpu(const uint8_t rho[32], int k,
                             qs_poly_t matrix[QS_MATVEC_MAX_K][QS_MATVEC_MAX_K]);

/* Deterministic generator for NTT-domain workload inputs (rho, s, e). */
int qs_matvec_ntt_domain_generate(qs_matvec_ntt_domain_key_t *keys,
                                  size_t key_count, int k, uint64_t seed);

/* Serial C NTT-domain workload: generate A, NTT(s), NTT(e), t = A o s + e. */
int qs_matvec_ntt_domain_cpu(const qs_matvec_ntt_domain_key_t *keys,
                             size_t key_count, qs_matvec_result_t *results);

/* CUDA Stage 3 APIs (available when CUDA is enabled). */
int qs_cuda_sample_matrix_a(const uint8_t *rhos, size_t key_count, int k,
                            qs_poly_t *out_matrices);

int qs_cuda_matvec_ntt_domain(const qs_matvec_ntt_domain_key_t *keys,
                              size_t key_count, qs_matvec_result_t *results,
                              qs_mapping_mode_t mapping,
                              qs_reduction_mode_t reduction,
                              qs_stage3_timing_t *timing);

#ifdef __cplusplus
}
#endif

#endif
