#include "qs_mlkem_ek.h"
#ifdef QS_HAVE_CUDA
#include "qs_cuda.h"
#endif
#include "test_vectors/mlkem_acvp_vectors.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_ek(const char *mode, int tc_id, int k,
                    const uint8_t *got, const uint8_t *exp, size_t len)
{
    if (memcmp(got, exp, len) == 0) return 0;
    for (size_t i = 0; i < len; ++i) {
        if (got[i] != exp[i]) {
            fprintf(stderr, "%s MISMATCH tcId=%d k=%d byte=%zu exp=0x%02x got=0x%02x\n",
                    mode, tc_id, k, i, exp[i], got[i]);
            return 1;
        }
    }
    return 1;
}

int main(void)
{
    const size_t nvec = sizeof(MLKEM_ACVP_EK_VECTORS) / sizeof(MLKEM_ACVP_EK_VECTORS[0]);
    uint8_t ek[QS_MLKEM_EK_MAX_BYTES];

    /* 1. Serial single-key against all official NIST ACVP ML-KEM-keyGen-FIPS203 vectors */
    for (size_t i = 0; i < nvec; ++i) {
        const mlkem_acvp_ek_vector_t *v = &MLKEM_ACVP_EK_VECTORS[i];
        qs_mlkem_ek_timing_t t;
        if (qs_mlkem_keygen_ek_serial(v->d, v->k, ek, &t) != 0) {
            fprintf(stderr, "Serial keygen failed for tcId=%d\n", v->tc_id);
            return 1;
        }
        if (check_ek("Serial", v->tc_id, v->k, ek, v->ek, v->ek_len) != 0) {
            return 1;
        }
    }
    printf("Serial single-key PASS: all %zu official ACVP vectors matched byte-for-byte\n", nvec);

    /* 2. Batch verification across all vectors per k (25 per k) */
    for (int k = 2; k <= 4; ++k) {
        size_t count = 0U;
        for (size_t i = 0; i < nvec; ++i) {
            if (MLKEM_ACVP_EK_VECTORS[i].k == k) ++count;
        }
        const size_t ek_len = (size_t)k * 384U + 32U;
        uint8_t *seeds = (uint8_t *)malloc(count * 32U);
        uint8_t *exp_eks = (uint8_t *)malloc(count * ek_len);
        uint8_t *got_eks = (uint8_t *)malloc(count * ek_len);
        if (!seeds || !exp_eks || !got_eks) return 1;

        size_t idx = 0U;
        for (size_t i = 0; i < nvec; ++i) {
            if (MLKEM_ACVP_EK_VECTORS[i].k == k) {
                memcpy(seeds + idx * 32U, MLKEM_ACVP_EK_VECTORS[i].d, 32U);
                memcpy(exp_eks + idx * ek_len, MLKEM_ACVP_EK_VECTORS[i].ek, ek_len);
                ++idx;
            }
        }

        qs_mlkem_ek_timing_t t_batch;
        if (qs_mlkem_keygen_ek_batch_serial(seeds, count, k, got_eks, &t_batch) != 0 ||
            memcmp(got_eks, exp_eks, count * ek_len) != 0) {
            fprintf(stderr, "Batch serial mismatch for k=%d\n", k);
            free(seeds); free(exp_eks); free(got_eks);
            return 1;
        }
        printf("Batch serial PASS: k=%d (%zu vectors) e2e=%.3fms\n", k, count, t_batch.end_to_end_ms);

#ifdef QS_HAVE_OPENMP
        qs_mlkem_ek_timing_t t_omp;
        if (qs_mlkem_keygen_ek_batch_openmp(seeds, count, k, got_eks, 4, &t_omp) != 0 ||
            memcmp(got_eks, exp_eks, count * ek_len) != 0) {
            fprintf(stderr, "OpenMP batch mismatch for k=%d\n", k);
            free(seeds); free(exp_eks); free(got_eks);
            return 1;
        }
        printf("Batch OpenMP PASS: k=%d (%zu vectors) e2e=%.3fms\n", k, count, t_omp.end_to_end_ms);
#endif

#ifdef QS_HAVE_CUDA
        int cnt = 0;
        if (qs_cuda_device_count(&cnt) == 0 && cnt > 0) {
            const qs_mapping_mode_t maps[3] = {
                QS_MAP_PER_KEY, QS_MAP_PER_POLY, QS_MAP_PER_BUTTERFLY_SMEM
            };
            const char *mnames[3] = {"per_key", "per_poly", "per_butterfly_smem"};
            for (int m = 0; m < 3; ++m) {
                qs_mlkem_ek_timing_t t_cuda;
                if (qs_mlkem_keygen_ek_batch_cuda(seeds, count, k, got_eks,
                        maps[m], QS_RED_MOD_Q, &t_cuda) != 0 ||
                    memcmp(got_eks, exp_eks, count * ek_len) != 0) {
                    fprintf(stderr, "CUDA batch mismatch for k=%d (%s)\n", k, mnames[m]);
                    free(seeds); free(exp_eks); free(got_eks);
                    return 1;
                }
                printf("Batch CUDA (%s) PASS: k=%d (%zu vectors) hash=%.3fms gpu_gen=%.3fms gpu_comp=%.3fms enc=%.3fms e2e=%.3fms\n",
                       mnames[m], k, count, t_cuda.cpu_hash_sample_ms, t_cuda.gpu_gen_ms,
                       t_cuda.gpu_compute_ms, t_cuda.encode_ms, t_cuda.end_to_end_ms);
            }
#ifdef QS_HAVE_OPENMP
            qs_mlkem_ek_timing_t t_cuda_omp;
            if (qs_mlkem_keygen_ek_batch_cuda_openmp(seeds, count, k, got_eks,
                    QS_MAP_PER_BUTTERFLY_SMEM, QS_RED_MOD_Q, 4, &t_cuda_omp) != 0 ||
                memcmp(got_eks, exp_eks, count * ek_len) != 0) {
                fprintf(stderr, "CUDA+OpenMP batch mismatch for k=%d\n", k);
                free(seeds); free(exp_eks); free(got_eks);
                return 1;
            }
            printf("Batch CUDA+OpenMP PASS: k=%d (%zu vectors, th=4) hash=%.3fms gpu_gen=%.3fms gpu_comp=%.3fms enc=%.3fms e2e=%.3fms\n",
                   k, count, t_cuda_omp.cpu_hash_sample_ms, t_cuda_omp.gpu_gen_ms,
                   t_cuda_omp.gpu_compute_ms, t_cuda_omp.encode_ms, t_cuda_omp.end_to_end_ms);
#endif
        }
#endif

        free(seeds);
        free(exp_eks);
        free(got_eks);
    }

    return 0;
}
