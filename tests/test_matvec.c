#include "qs_matvec.h"

#include <stdio.h>
#include <stdlib.h>

static int equal_results(const qs_matvec_result_t *a,
                         const qs_matvec_result_t *b,
                         size_t count, int k)
{
    for (size_t key = 0; key < count; ++key)
        for (int row = 0; row < k; ++row)
            for (int coefficient = 0; coefficient < 256; ++coefficient)
                if (a[key].value[row].coefficients[coefficient] !=
                    b[key].value[row].coefficients[coefficient]) return 0;
    return 1;
}

int main(void)
{
    const size_t key_count = 3U;
    qs_matvec_key_t *keys = calloc(key_count, sizeof(*keys));
    qs_matvec_result_t *ntt = calloc(key_count, sizeof(*ntt));
    qs_matvec_result_t *schoolbook = calloc(key_count, sizeof(*schoolbook));
    if (keys == NULL || ntt == NULL || schoolbook == NULL) return EXIT_FAILURE;

    for (int k = 2; k <= 4; ++k) {
        if (qs_matvec_generate(keys, key_count, k, UINT64_C(0x1234abcd)) != 0 ||
            qs_matvec_ntt(keys, key_count, ntt) != 0 ||
            qs_matvec_schoolbook(keys, key_count, schoolbook) != 0 ||
            !equal_results(ntt, schoolbook, key_count, k)) {
            fprintf(stderr, "matrix-vector NTT/schoolbook mismatch for k=%d\n", k);
            free(keys); free(ntt); free(schoolbook);
            return EXIT_FAILURE;
        }
#ifdef QS_HAVE_OPENMP
        for (int threads = 1; threads <= 8; threads *= 2) {
            qs_matvec_result_t parallel[3];
            if (qs_matvec_ntt_openmp(keys, key_count, parallel, threads) != 0 ||
                !equal_results(ntt, parallel, key_count, k)) {
                fprintf(stderr, "OpenMP output mismatch for k=%d threads=%d\n", k, threads);
                free(keys); free(ntt); free(schoolbook);
                return EXIT_FAILURE;
            }
        }
#endif
    }

    free(keys); free(ntt); free(schoolbook);
    puts("Matrix-vector NTT, schoolbook, and available OpenMP outputs match.");
    return EXIT_SUCCESS;
}
