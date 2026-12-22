#define _POSIX_C_SOURCE 200809L
#include "qs_matvec.h"
#ifdef QS_HAVE_CUDA
#include "qs_cuda.h"
#endif

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef QS_SOURCE_REVISION
#define QS_SOURCE_REVISION "unknown"
#endif
#ifndef QS_BUILD_TYPE
#define QS_BUILD_TYPE "unknown"
#endif
#ifndef QS_BUILD_FLAGS
#define QS_BUILD_FLAGS "unknown"
#endif
#ifndef QS_COMPILER
#define QS_COMPILER "unknown"
#endif
#ifndef QS_SOURCE_DIRTY
#define QS_SOURCE_DIRTY "unknown"
#endif

enum { WARMUPS = 5, REPEATS = 30, KEY_COUNT = 16 };

static double now_seconds(void)
{
    struct timespec ts;
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1.0e9;
}

static int compare_double(const void *left, const void *right)
{
    const double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static double percentile95(const double *samples)
{
    double ordered[REPEATS];
    memcpy(ordered, samples, sizeof(ordered));
    qsort(ordered, REPEATS, sizeof(ordered[0]), compare_double);
    return ordered[28]; /* nearest-rank P95: ceil(0.95 * 30) = 29th */
}

static int equal_results(const qs_matvec_result_t *a,
                         const qs_matvec_result_t *b, int k)
{
    for (int key = 0; key < KEY_COUNT; ++key)
        for (int row = 0; row < k; ++row)
            for (int coefficient = 0; coefficient < 256; ++coefficient)
                if (a[key].value[row].coefficients[coefficient] !=
                    b[key].value[row].coefficients[coefficient]) return 0;
    return 1;
}

static int write_observations(FILE *file, const char *method, const char *metric,
                              int k, int threads,
                              const double samples[REPEATS])
{
    double sorted[REPEATS];
    memcpy(sorted, samples, sizeof(sorted));
    qsort(sorted, REPEATS, sizeof(sorted[0]), compare_double);
    const double median = (sorted[14] + sorted[15]) * 0.5;
    const double p95 = percentile95(samples);
    printf("%s %s k=%d threads=%d median=%.3f ms p95=%.3f ms\n",
           method, metric, k, threads, median * 1000.0, p95 * 1000.0);
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        if (fprintf(file, "%s,%s,%d,%d,%d,%.9f,%.9f,%.9f,\"%s\",%s,\"%s\",\"%s\",\"%s\"\n",
                    method, metric, k, KEY_COUNT, threads, samples[repeat], median, p95,
                    QS_SOURCE_REVISION, QS_SOURCE_DIRTY, QS_BUILD_TYPE, QS_COMPILER,
                    QS_BUILD_FLAGS) < 0) return -1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *csv_path = argc == 3 && strcmp(argv[1], "--output") == 0
        ? argv[2] : "matvec_observations.csv";
    if (argc != 1 && argc != 3) {
        fprintf(stderr, "usage: qs_matvec_benchmark [--output CSV]\n");
        return EXIT_FAILURE;
    }
    FILE *file = fopen(csv_path, "w");
    if (file == NULL) { perror(csv_path); return EXIT_FAILURE; }
    fprintf(file, "method,metric,k,key_count,threads,seconds,median_seconds,p95_seconds,git_commit,git_dirty,build_type,compiler,compiler_flags\n");
    printf("compiler=%s (%s) build_type=%s flags=%s git_commit=%s git_dirty=%s warmups=%d repeats=%d keys=%d\n",
           __VERSION__, QS_COMPILER, QS_BUILD_TYPE, QS_BUILD_FLAGS, QS_SOURCE_REVISION,
           QS_SOURCE_DIRTY,
           WARMUPS, REPEATS, KEY_COUNT);

    qs_matvec_key_t keys[KEY_COUNT];
    qs_matvec_result_t serial[KEY_COUNT], reference[KEY_COUNT];
#ifdef QS_HAVE_OPENMP
    qs_matvec_result_t parallel[KEY_COUNT];
#endif
#ifdef QS_HAVE_CUDA
    qs_matvec_result_t gpu[KEY_COUNT];
#endif
    for (int k = 2; k <= 4; ++k) {
        if (qs_matvec_generate(keys, KEY_COUNT, k, UINT64_C(0x514d4154564543)) != 0 ||
            qs_matvec_ntt(keys, KEY_COUNT, serial) != 0 ||
            qs_matvec_schoolbook(keys, KEY_COUNT, reference) != 0 ||
            !equal_results(serial, reference, k)) {
            fprintf(stderr, "pre-timing correctness failed at k=%d\n", k);
            fclose(file); return EXIT_FAILURE;
        }
        double serial_samples[REPEATS];
        for (int i = 0; i < WARMUPS + REPEATS; ++i) {
            const double start = now_seconds();
            if (qs_matvec_ntt(keys, KEY_COUNT, serial) != 0) {
                fclose(file); return EXIT_FAILURE;
            }
            const double elapsed = now_seconds() - start;
            if (i >= WARMUPS) serial_samples[i - WARMUPS] = elapsed;
            if (i >= WARMUPS && !equal_results(serial, reference, k)) {
                fprintf(stderr, "post-timing serial correctness failed\n");
                fclose(file); return EXIT_FAILURE;
            }
        }
        if (write_observations(file, "serial_ntt", "end_to_end", k, 1, serial_samples) != 0) {
            fclose(file); return EXIT_FAILURE;
        }
#ifdef QS_HAVE_OPENMP
        for (int threads = 1; threads <= 8; threads *= 2) {
            if (qs_matvec_ntt_openmp(keys, KEY_COUNT, parallel, threads) != 0 ||
                !equal_results(serial, parallel, k)) {
                fprintf(stderr, "pre-timing OpenMP correctness failed k=%d threads=%d\n", k, threads);
                fclose(file); return EXIT_FAILURE;
            }
            double samples[REPEATS];
            for (int i = 0; i < WARMUPS + REPEATS; ++i) {
                const double start = now_seconds();
                if (qs_matvec_ntt_openmp(keys, KEY_COUNT, parallel, threads) != 0) {
                    fclose(file); return EXIT_FAILURE;
                }
                const double elapsed = now_seconds() - start;
                if (i >= WARMUPS) samples[i - WARMUPS] = elapsed;
                if (i >= WARMUPS && !equal_results(serial, parallel, k)) {
                    fprintf(stderr, "post-timing OpenMP correctness failed\n");
                    fclose(file); return EXIT_FAILURE;
                }
            }
            if (write_observations(file, "openmp_ntt", "end_to_end", k, threads, samples) != 0) {
                fclose(file); return EXIT_FAILURE;
            }
        }
#endif
#ifdef QS_HAVE_CUDA
        if (qs_cuda_matvec_ntt(keys, KEY_COUNT, gpu, NULL) != 0 ||
            !equal_results(serial, gpu, k)) {
            fprintf(stderr, "pre-timing CUDA correctness failed at k=%d\n", k);
            fclose(file); return EXIT_FAILURE;
        }
        double end_to_end[REPEATS], compute[REPEATS], h2d[REPEATS], d2h[REPEATS], transfer[REPEATS];
        for (int i = 0; i < WARMUPS + REPEATS; ++i) {
            qs_cuda_matvec_timing_t timing;
            const double start = now_seconds();
            if (qs_cuda_matvec_ntt(keys, KEY_COUNT, gpu, &timing) != 0) {
                fprintf(stderr, "CUDA matrix-vector run failed at k=%d\n", k);
                fclose(file); return EXIT_FAILURE;
            }
            const double elapsed = now_seconds() - start;
            if (i >= WARMUPS) {
                const int sample = i - WARMUPS;
                end_to_end[sample] = elapsed;
                compute[sample] = timing.device_compute_ms / 1000.0;
                h2d[sample] = timing.host_to_device_ms / 1000.0;
                d2h[sample] = timing.device_to_host_ms / 1000.0;
                transfer[sample] = (timing.host_to_device_ms + timing.device_to_host_ms) / 1000.0;
            }
            if (i >= WARMUPS && !equal_results(serial, gpu, k)) {
                fprintf(stderr, "post-timing CUDA correctness failed at k=%d\n", k);
                fclose(file); return EXIT_FAILURE;
            }
        }
        if (write_observations(file, "cuda_ntt", "compute", k, 1, compute) != 0 ||
            write_observations(file, "cuda_ntt", "h2d", k, 1, h2d) != 0 ||
            write_observations(file, "cuda_ntt", "d2h", k, 1, d2h) != 0 ||
            write_observations(file, "cuda_ntt", "transfer", k, 1, transfer) != 0 ||
            write_observations(file, "cuda_ntt", "end_to_end", k, 1, end_to_end) != 0) {
            fclose(file); return EXIT_FAILURE;
        }
#endif
    }
    if (fclose(file) != 0) { perror("close CSV"); return EXIT_FAILURE; }
    printf("raw observations: %s\n", csv_path);
    return EXIT_SUCCESS;
}
