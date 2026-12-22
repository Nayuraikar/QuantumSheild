#define _DARWIN_C_SOURCE 1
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
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <ctype.h>
#endif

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

enum { WARMUPS = 5, REPEATS = 30 };
static const size_t key_counts[] = {1U, 16U, 64U, 256U, 1024U, 4096U};

static double now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1.0e9;
}

static int compare_double(const void *left, const void *right)
{
    const double a = *(const double *)left, b = *(const double *)right;
    return (a > b) - (a < b);
}

static void summarize(const double samples[REPEATS], double *median, double *p95)
{
    double ordered[REPEATS];
    memcpy(ordered, samples, sizeof(ordered));
    qsort(ordered, REPEATS, sizeof(ordered[0]), compare_double);
    *median = (ordered[14] + ordered[15]) * 0.5;
    *p95 = ordered[28]; /* nearest-rank ceil(0.95 * 30), one-based rank 29 */
}

static int results_equal(const qs_matvec_result_t *a,
                         const qs_matvec_result_t *b,
                         size_t key_count, int k)
{
    for (size_t key = 0; key < key_count; ++key)
        for (int row = 0; row < k; ++row)
            for (int coefficient = 0; coefficient < 256; ++coefficient)
                if (a[key].value[row].coefficients[coefficient] !=
                    b[key].value[row].coefficients[coefficient]) return 0;
    return 1;
}

static void cpu_identity(char *model, size_t model_capacity, long *logical_cores)
{
    (void)snprintf(model, model_capacity, "unknown");
#if defined(__APPLE__)
    size_t length = model_capacity;
    if (sysctlbyname("machdep.cpu.brand_string", model, &length, NULL, 0) != 0 || length == 0U)
        (void)snprintf(model, model_capacity, "unknown");
    int core_count = 0;
    length = sizeof(core_count);
    if (sysctlbyname("hw.logicalcpu", &core_count, &length, NULL, 0) == 0 && core_count > 0)
        *logical_cores = (long)core_count;
    else
        *logical_cores = 0;
#elif defined(__linux__)
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    *logical_cores = cores > 0 ? cores : 0;
    FILE *cpuinfo = fopen("/proc/cpuinfo", "r");
    if (cpuinfo != NULL) {
        char line[512];
        while (fgets(line, sizeof(line), cpuinfo) != NULL) {
            char *colon = strchr(line, ':');
            if (colon == NULL) continue;
            *colon = '\0';
            char *name = line;
            while (isspace((unsigned char)*name)) ++name;
            if (strcmp(name, "model name") == 0 || strcmp(name, "Hardware") == 0 ||
                strcmp(name, "Processor") == 0) {
                char *value = colon + 1;
                while (isspace((unsigned char)*value)) ++value;
                value[strcspn(value, "\r\n")] = '\0';
                (void)snprintf(model, model_capacity, "%s", value);
                break;
            }
        }
        fclose(cpuinfo);
    }
#endif
}

static int csv_quoted(FILE *file, const char *value)
{
    if (fputc('"', file) == EOF) return -1;
    for (const char *p = value; *p != '\0'; ++p) {
        if (*p == '"' && fputc('"', file) == EOF) return -1;
        if (fputc(*p, file) == EOF) return -1;
    }
    return fputc('"', file) == EOF ? -1 : 0;
}

static int write_row(FILE *file, const char *method, const char *metric,
                     int k, size_t key_count, int threads, int repeat,
                     const char *status, double seconds, double median, double p95,
                     const char *cpu_model, long logical_cores)
{
    if (fprintf(file, "%s,%s,%d,%zu,%d,%d,", method, metric, k, key_count,
                threads, repeat) < 0) return -1;
    if (strcmp(status, "ok") == 0) {
        if (fprintf(file, "%.9f,%.9f,%.9f,ok,", seconds, median, p95) < 0) return -1;
    } else if (fprintf(file, ",,,%s,", status) < 0) return -1;
    if (csv_quoted(file, cpu_model) != 0 ||
        fprintf(file, ",%ld,\"%s\",%s,\"%s\",\"%s\",\"%s\"\n",
                logical_cores, QS_SOURCE_REVISION, QS_SOURCE_DIRTY, QS_BUILD_TYPE,
                QS_COMPILER, QS_BUILD_FLAGS) < 0) return -1;
    return 0;
}

static int write_samples(FILE *file, const char *method, const char *metric,
                         int k, size_t key_count, int threads,
                         const double samples[REPEATS], const char *cpu_model,
                         long logical_cores)
{
    double median = 0.0, p95 = 0.0;
    summarize(samples, &median, &p95);
    printf("%s %s k=%d keys=%zu threads=%d median=%.3f ms p95=%.3f ms\n",
           method, metric, k, key_count, threads, median * 1000.0, p95 * 1000.0);
    for (int repeat = 0; repeat < REPEATS; ++repeat)
        if (write_row(file, method, metric, k, key_count, threads, repeat, "ok",
                      samples[repeat], median, p95, cpu_model, logical_cores) != 0)
            return -1;
    return 0;
}

static int write_status(FILE *file, const char *method, const char *metric,
                        int k, size_t key_count, int threads, const char *status,
                        const char *cpu_model, long logical_cores)
{
    return write_row(file, method, metric, k, key_count, threads, -1, status,
                     0.0, 0.0, 0.0, cpu_model, logical_cores);
}

static int benchmark_cpu_method(FILE *file, const char *method, int k,
                                size_t key_count, int threads,
                                const qs_matvec_key_t *keys,
                                const qs_matvec_result_t *serial_reference,
                                qs_matvec_result_t *output,
                                const char *cpu_model, long logical_cores)
{
    double samples[REPEATS];
    for (int iteration = 0; iteration < WARMUPS + REPEATS; ++iteration) {
        const double start = now_seconds();
        const int result = strcmp(method, "serial_ntt") == 0
            ? qs_matvec_ntt(keys, key_count, output)
#ifdef QS_HAVE_OPENMP
            : qs_matvec_ntt_openmp(keys, key_count, output, threads);
#else
            : -1;
#endif
        const double elapsed = now_seconds() - start;
        if (result != 0) {
            (void)write_status(file, method, "end_to_end", k, key_count, threads,
                               "execution_failed", cpu_model, logical_cores);
            return -1;
        }
        if (iteration >= WARMUPS) {
            samples[iteration - WARMUPS] = elapsed;
            /* This check follows the stop timestamp and is outside the interval. */
            if (!results_equal(serial_reference, output, key_count, k)) {
                (void)write_status(file, method, "end_to_end", k, key_count,
                                   threads, "correctness_failed", cpu_model, logical_cores);
                return -1;
            }
        }
    }
    return write_samples(file, method, "end_to_end", k, key_count, threads,
                         samples, cpu_model, logical_cores);
}

#ifdef QS_HAVE_CUDA
static int write_cuda_unavailable(FILE *file, int k, size_t key_count,
                                  const char *status, const char *cpu_model,
                                  long logical_cores)
{
    const char *metrics[] = {"compute", "h2d", "d2h", "transfer", "end_to_end"};
    for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i)
        if (write_status(file, "cuda_ntt", metrics[i], k, key_count, 1,
                         status, cpu_model, logical_cores) != 0) return -1;
    return 0;
}
#endif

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
    char cpu_model[256];
    long logical_cores = 0;
    cpu_identity(cpu_model, sizeof(cpu_model), &logical_cores);
    if (fprintf(file, "method,metric,k,key_count,threads,repeat,seconds,median_seconds,p95_seconds,status,cpu_model,logical_cores,git_commit,git_dirty,build_type,compiler,compiler_flags\n") < 0) {
        fclose(file); return EXIT_FAILURE;
    }
    printf("compiler=%s (%s) build_type=%s flags=%s git_commit=%s git_dirty=%s cpu=\"%s\" logical_cores=%ld warmups=%d repeats=%d\n",
           __VERSION__, QS_COMPILER, QS_BUILD_TYPE, QS_BUILD_FLAGS, QS_SOURCE_REVISION,
           QS_SOURCE_DIRTY, cpu_model, logical_cores, WARMUPS, REPEATS);

    int overall_status = 0;
    for (int k = 2; k <= 4; ++k) {
        for (size_t count_index = 0;
             count_index < sizeof(key_counts) / sizeof(key_counts[0]); ++count_index) {
            const size_t key_count = key_counts[count_index];
            qs_matvec_key_t *keys = (qs_matvec_key_t *)malloc(key_count * sizeof(*keys));
            qs_matvec_result_t *serial = (qs_matvec_result_t *)malloc(key_count * sizeof(*serial));
            qs_matvec_result_t *serial_output = (qs_matvec_result_t *)malloc(key_count * sizeof(*serial_output));
            qs_matvec_result_t *openmp = (qs_matvec_result_t *)malloc(key_count * sizeof(*openmp));
            if (keys == NULL || serial == NULL || serial_output == NULL || openmp == NULL) {
                free(keys); free(serial); free(serial_output); free(openmp);
                if (write_status(file, "serial_ntt", "end_to_end", k, key_count, 1,
                                 "host_memory_unavailable", cpu_model, logical_cores) != 0) overall_status = 1;
#ifdef QS_HAVE_OPENMP
                for (int threads = 1; threads <= 8; threads *= 2)
                    if (write_status(file, "openmp_ntt", "end_to_end", k, key_count,
                                     threads, "host_memory_unavailable", cpu_model,
                                     logical_cores) != 0) overall_status = 1;
#endif
#ifdef QS_HAVE_CUDA
                if (write_cuda_unavailable(file, k, key_count, "host_memory_unavailable",
                                           cpu_model, logical_cores) != 0)
                    overall_status = 1;
#endif
                continue;
            }

            if (qs_matvec_generate(keys, key_count, k,
                    UINT64_C(0x514d4154564543) ^ (uint64_t)key_count ^ (uint64_t)k) != 0 ||
                qs_matvec_ntt(keys, key_count, serial) != 0) {
                (void)write_status(file, "serial_ntt", "end_to_end", k, key_count, 1,
                                   "reference_failed", cpu_model, logical_cores);
                free(keys); free(serial); free(serial_output); free(openmp);
                overall_status = 1;
                continue;
            }

            if (benchmark_cpu_method(file, "serial_ntt", k, key_count, 1, keys,
                    serial, serial_output, cpu_model, logical_cores) != 0) overall_status = 1;
#ifdef QS_HAVE_OPENMP
            for (int threads = 1; threads <= 8; threads *= 2)
                if (benchmark_cpu_method(file, "openmp_ntt", k, key_count, threads,
                        keys, serial, openmp, cpu_model, logical_cores) != 0) overall_status = 1;
#endif
#ifdef QS_HAVE_CUDA
            qs_matvec_result_t *gpu = (qs_matvec_result_t *)malloc(key_count * sizeof(*gpu));
            if (gpu == NULL) {
                if (write_cuda_unavailable(file, k, key_count, "host_memory_unavailable",
                                           cpu_model, logical_cores) != 0)
                    overall_status = 1;
            } else if (qs_cuda_matvec_ntt(keys, key_count, gpu, NULL) != 0) {
                if (write_cuda_unavailable(file, k, key_count,
                        "cuda_execution_failed_or_device_memory_unavailable",
                        cpu_model, logical_cores) != 0)
                    overall_status = 1;
            } else if (!results_equal(serial, gpu, key_count, k)) {
                (void)write_cuda_unavailable(file, k, key_count, "correctness_failed",
                                             cpu_model, logical_cores);
                fprintf(stderr, "CUDA pre-timing correctness failed k=%d keys=%zu\n", k, key_count);
                overall_status = 1;
            } else {
                double end_to_end[REPEATS], compute[REPEATS], h2d[REPEATS];
                double d2h[REPEATS], transfer[REPEATS];
                int cuda_failed = 0;
                const char *cuda_failure_status =
                    "cuda_execution_failed_or_device_memory_unavailable";
                for (int iteration = 0; iteration < WARMUPS + REPEATS; ++iteration) {
                    qs_cuda_matvec_timing_t timing;
                    const double start = now_seconds();
                    const int result = qs_cuda_matvec_ntt(keys, key_count, gpu, &timing);
                    const double elapsed = now_seconds() - start;
                    if (result != 0) { cuda_failed = 1; break; }
                    if (iteration >= WARMUPS) {
                        const int sample = iteration - WARMUPS;
                        end_to_end[sample] = elapsed;
                        compute[sample] = timing.device_compute_ms / 1000.0;
                        h2d[sample] = timing.host_to_device_ms / 1000.0;
                        d2h[sample] = timing.device_to_host_ms / 1000.0;
                        transfer[sample] = h2d[sample] + d2h[sample];
                        /* Exact comparison is after the host end timestamp. */
                        if (!results_equal(serial, gpu, key_count, k)) {
                            fprintf(stderr, "CUDA timed-run correctness failed k=%d keys=%zu\n", k, key_count);
                            cuda_failure_status = "correctness_failed";
                            cuda_failed = 1; overall_status = 1; break;
                        }
                    }
                }
                if (cuda_failed) {
                    if (write_cuda_unavailable(file, k, key_count, cuda_failure_status,
                                               cpu_model, logical_cores) != 0)
                        overall_status = 1;
                } else if (write_samples(file, "cuda_ntt", "compute", k, key_count, 1,
                            compute, cpu_model, logical_cores) != 0 ||
                           write_samples(file, "cuda_ntt", "h2d", k, key_count, 1,
                            h2d, cpu_model, logical_cores) != 0 ||
                           write_samples(file, "cuda_ntt", "d2h", k, key_count, 1,
                            d2h, cpu_model, logical_cores) != 0 ||
                           write_samples(file, "cuda_ntt", "transfer", k, key_count, 1,
                            transfer, cpu_model, logical_cores) != 0 ||
                           write_samples(file, "cuda_ntt", "end_to_end", k, key_count, 1,
                            end_to_end, cpu_model, logical_cores) != 0) {
                    overall_status = 1;
                }
            }
            free(gpu);
#endif
            free(keys); free(serial); free(serial_output); free(openmp);
        }
    }
    if (fclose(file) != 0) { perror("close CSV"); return EXIT_FAILURE; }
    printf("raw observations: %s\n", csv_path);
    return overall_status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
