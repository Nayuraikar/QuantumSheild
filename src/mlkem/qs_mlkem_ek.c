#define _POSIX_C_SOURCE 200809L
#include "qs_mlkem_ek.h"

#include "qs_math.h"
#include "qs_ntt.h"
#include "qs_params.h"
#include "qs_stage3.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef QS_HAVE_OPENMP
#include <omp.h>
#endif

static double now_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static void sample_poly_cbd(const uint8_t *buf, int eta, qs_poly_t *out)
{
    for (int i = 0; i < QS_POLY_DEGREE; ++i) {
        int x = 0;
        int y = 0;
        for (int j = 0; j < eta; ++j) {
            const int bit_x = 2 * i * eta + j;
            const int bit_y = 2 * i * eta + eta + j;
            x += (buf[bit_x >> 3] >> (bit_x & 7)) & 1;
            y += (buf[bit_y >> 3] >> (bit_y & 7)) & 1;
        }
        int32_t d = (int32_t)(x - y);
        if (d < 0) d += QS_MODULUS;
        out->coefficients[i] = (qs_coeff_t)d;
    }
}

static void expand_seed_and_sample_se(const uint8_t d[32], int k,
                                      uint8_t rho[32],
                                      qs_poly_t secret[QS_MATVEC_MAX_K],
                                      qs_poly_t error[QS_MATVEC_MAX_K])
{
    uint8_t g_in[33];
    uint8_t g_out[64];
    memcpy(g_in, d, 32U);
    g_in[32] = (uint8_t)k;
    qs_sha3_512(g_in, 33U, g_out);
    memcpy(rho, g_out, 32U);

    const int eta = (k == 2) ? 3 : 2;
    const size_t prf_len = (size_t)(64 * eta);
    uint8_t prf_in[33];
    uint8_t prf_out[192];
    memcpy(prf_in, g_out + 32U, 32U);

    uint8_t nonce = 0U;
    for (int i = 0; i < k; ++i) {
        prf_in[32] = nonce++;
        qs_shake256(prf_in, 33U, prf_out, prf_len);
        sample_poly_cbd(prf_out, eta, &secret[i]);
    }
    for (int i = 0; i < k; ++i) {
        prf_in[32] = nonce++;
        qs_shake256(prf_in, 33U, prf_out, prf_len);
        sample_poly_cbd(prf_out, eta, &error[i]);
    }
}

int qs_mlkem_encode_ek(const qs_poly_t *t_hat, int k, const uint8_t rho[32], uint8_t *ek)
{
    if (t_hat == NULL || rho == NULL || ek == NULL || k < 2 || k > QS_MATVEC_MAX_K) {
        return -1;
    }
    for (int r = 0; r < k; ++r) {
        uint8_t *dst = ek + (size_t)r * 384U;
        for (int i = 0; i < 128; ++i) {
            const uint16_t c0 = (uint16_t)qs_mod_reduce(t_hat[r].coefficients[2 * i]);
            const uint16_t c1 = (uint16_t)qs_mod_reduce(t_hat[r].coefficients[2 * i + 1]);
            dst[3 * i + 0] = (uint8_t)(c0 & 0xFFU);
            dst[3 * i + 1] = (uint8_t)(((c0 >> 8U) & 0x0FU) | ((c1 & 0x0FU) << 4U));
            dst[3 * i + 2] = (uint8_t)((c1 >> 4U) & 0xFFU);
        }
    }
    memcpy(ek + (size_t)k * 384U, rho, 32U);
    return 0;
}

int qs_mlkem_keygen_ek_serial(const uint8_t d[32], int k, uint8_t *ek,
                              qs_mlkem_ek_timing_t *timing)
{
    if (timing) memset(timing, 0, sizeof(*timing));
    if (d == NULL || ek == NULL || k < 2 || k > QS_MATVEC_MAX_K) return -1;

    const double t0 = now_ms();
    qs_matvec_ntt_domain_key_t key;
    key.k = k;
    expand_seed_and_sample_se(d, k, key.rho, key.secret, key.error);
    const double t1 = now_ms();

    qs_matvec_result_t res;
    if (qs_matvec_ntt_domain_cpu(&key, 1U, &res) != 0) return -1;
    const double t2 = now_ms();

    if (qs_mlkem_encode_ek(res.value, k, key.rho, ek) != 0) return -1;
    const double t3 = now_ms();

    if (timing) {
        timing->cpu_hash_sample_ms = t1 - t0;
        timing->encode_ms = t3 - t2;
        timing->end_to_end_ms = t3 - t0;
    }
    return 0;
}

int qs_mlkem_keygen_ek_batch_serial(const uint8_t *seeds_d, size_t key_count, int k,
                                    uint8_t *eks, qs_mlkem_ek_timing_t *timing)
{
    if (timing) memset(timing, 0, sizeof(*timing));
    if (key_count == 0U) return 0;
    if (seeds_d == NULL || eks == NULL || k < 2 || k > QS_MATVEC_MAX_K) return -1;

    qs_matvec_ntt_domain_key_t *keys = (qs_matvec_ntt_domain_key_t *)malloc(
        key_count * sizeof(qs_matvec_ntt_domain_key_t));
    qs_matvec_result_t *res = (qs_matvec_result_t *)malloc(
        key_count * sizeof(qs_matvec_result_t));
    if (!keys || !res) { free(keys); free(res); return -1; }

    const size_t ek_bytes = (size_t)k * 384U + 32U;
    const double t0 = now_ms();
    for (size_t i = 0U; i < key_count; ++i) {
        keys[i].k = k;
        expand_seed_and_sample_se(seeds_d + i * 32U, k, keys[i].rho,
                                  keys[i].secret, keys[i].error);
    }
    const double t1 = now_ms();
    if (qs_matvec_ntt_domain_cpu(keys, key_count, res) != 0) {
        free(keys); free(res); return -1;
    }
    const double t2 = now_ms();
    for (size_t i = 0U; i < key_count; ++i) {
        if (qs_mlkem_encode_ek(res[i].value, k, keys[i].rho, eks + i * ek_bytes) != 0) {
            free(keys); free(res); return -1;
        }
    }
    const double t3 = now_ms();
    if (timing) {
        timing->cpu_hash_sample_ms = t1 - t0;
        timing->encode_ms = t3 - t2;
        timing->end_to_end_ms = t3 - t0;
    }
    free(keys);
    free(res);
    return 0;
}

#ifdef QS_HAVE_OPENMP
int qs_mlkem_keygen_ek_batch_openmp(const uint8_t *seeds_d, size_t key_count, int k,
                                    uint8_t *eks, int thread_count,
                                    qs_mlkem_ek_timing_t *timing)
{
    if (timing) memset(timing, 0, sizeof(*timing));
    if (key_count == 0U) return 0;
    if (seeds_d == NULL || eks == NULL || k < 2 || k > QS_MATVEC_MAX_K ||
        thread_count < 1 || key_count > (size_t)LLONG_MAX) {
        return -1;
    }
    qs_matvec_ntt_domain_key_t *keys = (qs_matvec_ntt_domain_key_t *)malloc(
        key_count * sizeof(qs_matvec_ntt_domain_key_t));
    qs_matvec_result_t *res = (qs_matvec_result_t *)malloc(
        key_count * sizeof(qs_matvec_result_t));
    if (!keys || !res) { free(keys); free(res); return -1; }

    const size_t ek_bytes = (size_t)k * 384U + 32U;
    const double t0 = now_ms();
#pragma omp parallel for num_threads(thread_count) schedule(static)
    for (long long i = 0; i < (long long)key_count; ++i) {
        keys[i].k = k;
        expand_seed_and_sample_se(seeds_d + (size_t)i * 32U, k, keys[i].rho,
                                  keys[i].secret, keys[i].error);
    }
    const double t1 = now_ms();

    int failed = 0;
#pragma omp parallel for num_threads(thread_count) reduction(|:failed) schedule(static)
    for (long long i = 0; i < (long long)key_count; ++i) {
        if (qs_matvec_ntt_domain_cpu(&keys[i], 1U, &res[i]) != 0) failed = 1;
    }
    const double t2 = now_ms();

#pragma omp parallel for num_threads(thread_count) reduction(|:failed) schedule(static)
    for (long long i = 0; i < (long long)key_count; ++i) {
        if (qs_mlkem_encode_ek(res[i].value, k, keys[i].rho,
                               eks + (size_t)i * ek_bytes) != 0) {
            failed = 1;
        }
    }
    const double t3 = now_ms();
    if (timing) {
        timing->cpu_hash_sample_ms = t1 - t0;
        timing->encode_ms = t3 - t2;
        timing->end_to_end_ms = t3 - t0;
    }
    free(keys);
    free(res);
    return failed ? -1 : 0;
}
#endif

#ifdef QS_HAVE_CUDA
int qs_mlkem_keygen_ek_batch_cuda(const uint8_t *seeds_d, size_t key_count, int k,
                                  uint8_t *eks, qs_mapping_mode_t mapping,
                                  qs_reduction_mode_t reduction,
                                  qs_mlkem_ek_timing_t *timing)
{
    if (timing) memset(timing, 0, sizeof(*timing));
    if (key_count == 0U) return 0;
    if (seeds_d == NULL || eks == NULL || k < 2 || k > QS_MATVEC_MAX_K) return -1;

    qs_matvec_ntt_domain_key_t *keys = (qs_matvec_ntt_domain_key_t *)malloc(
        key_count * sizeof(qs_matvec_ntt_domain_key_t));
    qs_matvec_result_t *res = (qs_matvec_result_t *)malloc(
        key_count * sizeof(qs_matvec_result_t));
    if (!keys || !res) {
        free(keys);
        free(res);
        return -1;
    }

    const double t0 = now_ms();
    for (size_t i = 0U; i < key_count; ++i) {
        keys[i].k = k;
        expand_seed_and_sample_se(seeds_d + i * 32U, k, keys[i].rho,
                                  keys[i].secret, keys[i].error);
    }
    const double t1 = now_ms();

    qs_stage3_timing_t s3t;
    int rc = qs_cuda_matvec_ntt_domain(keys, key_count, res, mapping, reduction, &s3t);
    if (rc != 0) {
        free(keys);
        free(res);
        return -1;
    }

    const double t2 = now_ms();
    const size_t ek_bytes = (size_t)k * 384U + 32U;
    for (size_t i = 0U; i < key_count; ++i) {
        if (qs_mlkem_encode_ek(res[i].value, k, keys[i].rho, eks + i * ek_bytes) != 0) {
            free(keys);
            free(res);
            return -1;
        }
    }
    const double t3 = now_ms();

    if (timing) {
        timing->cpu_hash_sample_ms = t1 - t0;
        timing->gpu_gen_ms = s3t.generation_ms;
        timing->gpu_transfer_ms = s3t.transfer_ms;
        timing->gpu_compute_ms = s3t.compute_ms;
        timing->encode_ms = t3 - t2;
        timing->end_to_end_ms = t3 - t0;
    }

    free(keys);
    free(res);
    return 0;
}

#ifdef QS_HAVE_OPENMP
int qs_mlkem_keygen_ek_batch_cuda_openmp(const uint8_t *seeds_d, size_t key_count, int k,
                                         uint8_t *eks, qs_mapping_mode_t mapping,
                                         qs_reduction_mode_t reduction, int thread_count,
                                         qs_mlkem_ek_timing_t *timing)
{
    if (timing) memset(timing, 0, sizeof(*timing));
    if (key_count == 0U) return 0;
    if (seeds_d == NULL || eks == NULL || k < 2 || k > QS_MATVEC_MAX_K ||
        thread_count < 1 || key_count > (size_t)LLONG_MAX) {
        return -1;
    }

    qs_matvec_ntt_domain_key_t *keys = (qs_matvec_ntt_domain_key_t *)malloc(
        key_count * sizeof(qs_matvec_ntt_domain_key_t));
    qs_matvec_result_t *res = (qs_matvec_result_t *)malloc(
        key_count * sizeof(qs_matvec_result_t));
    if (!keys || !res) {
        free(keys);
        free(res);
        return -1;
    }

    const double t0 = now_ms();
#pragma omp parallel for num_threads(thread_count) schedule(static)
    for (long long i = 0; i < (long long)key_count; ++i) {
        keys[i].k = k;
        expand_seed_and_sample_se(seeds_d + (size_t)i * 32U, k, keys[i].rho,
                                  keys[i].secret, keys[i].error);
    }
    const double t1 = now_ms();

    qs_stage3_timing_t s3t;
    int rc = qs_cuda_matvec_ntt_domain(keys, key_count, res, mapping, reduction, &s3t);
    if (rc != 0) {
        free(keys);
        free(res);
        return -1;
    }

    const double t2 = now_ms();
    const size_t ek_bytes = (size_t)k * 384U + 32U;
    int enc_failed = 0;
#pragma omp parallel for num_threads(thread_count) reduction(|:enc_failed) schedule(static)
    for (long long i = 0; i < (long long)key_count; ++i) {
        if (qs_mlkem_encode_ek(res[i].value, k, keys[i].rho,
                               eks + (size_t)i * ek_bytes) != 0) {
            enc_failed = 1;
        }
    }
    const double t3 = now_ms();

    if (timing) {
        timing->cpu_hash_sample_ms = t1 - t0;
        timing->gpu_gen_ms = s3t.generation_ms;
        timing->gpu_transfer_ms = s3t.transfer_ms;
        timing->gpu_compute_ms = s3t.compute_ms;
        timing->encode_ms = t3 - t2;
        timing->end_to_end_ms = t3 - t0;
    }

    free(keys);
    free(res);
    return enc_failed ? -1 : 0;
}
#endif
#endif
