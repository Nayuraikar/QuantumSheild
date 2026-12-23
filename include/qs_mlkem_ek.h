#ifndef QS_MLKEM_EK_H
#define QS_MLKEM_EK_H

#include "qs_stage1.h"
#include "qs_stage2.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_MLKEM_EK_MAX_BYTES 1568U

typedef struct {
    double cpu_hash_sample_ms; /* SHA3-512(d||k) + SHAKE256 + SamplePolyCBD (+ SampleNTT on CPU) */
    double gpu_gen_ms;         /* CUDA SampleNTT matrix A generation (0 on CPU) */
    double gpu_transfer_ms;    /* CUDA H2D + D2H (0 on CPU) */
    double gpu_compute_ms;     /* CUDA NTT(s), NTT(e), A o s + e (0 on CPU) */
    double encode_ms;          /* ByteEncode_12(t_hat) || rho */
    double end_to_end_ms;
} qs_mlkem_ek_timing_t;

/* Cryptographic primitives in src/symmetric/qs_sha3.c */
void qs_sha3_512(const uint8_t *input, size_t in_len, uint8_t output[64]);
void qs_shake256(const uint8_t *input, size_t in_len, uint8_t *output, size_t out_len);

/* ByteEncode_12(t_hat) || rho */
int qs_mlkem_encode_ek(const qs_poly_t *t_hat, int k, const uint8_t rho[32], uint8_t *ek);

/* Serial C: single key and batch */
int qs_mlkem_keygen_ek_serial(const uint8_t d[32], int k, uint8_t *ek,
                              qs_mlkem_ek_timing_t *timing);
int qs_mlkem_keygen_ek_batch_serial(const uint8_t *seeds_d, size_t key_count, int k,
                                    uint8_t *eks, qs_mlkem_ek_timing_t *timing);

#ifdef QS_HAVE_OPENMP
int qs_mlkem_keygen_ek_batch_openmp(const uint8_t *seeds_d, size_t key_count, int k,
                                    uint8_t *eks, int thread_count,
                                    qs_mlkem_ek_timing_t *timing);
#endif

#ifdef QS_HAVE_CUDA
/* Reuses qs_cuda_matvec_ntt_domain from Stage 3 after CPU SHA3-512 + SHAKE256 + CBD. */
int qs_mlkem_keygen_ek_batch_cuda(const uint8_t *seeds_d, size_t key_count, int k,
                                  uint8_t *eks, qs_mapping_mode_t mapping,
                                  qs_reduction_mode_t reduction,
                                  qs_mlkem_ek_timing_t *timing);
#ifdef QS_HAVE_OPENMP
int qs_mlkem_keygen_ek_batch_cuda_openmp(const uint8_t *seeds_d, size_t key_count, int k,
                                         uint8_t *eks, qs_mapping_mode_t mapping,
                                         qs_reduction_mode_t reduction, int thread_count,
                                         qs_mlkem_ek_timing_t *timing);
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif
