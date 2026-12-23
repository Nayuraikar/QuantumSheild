#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L

#include "qs_mlkem_ek.h"
#ifdef QS_HAVE_CUDA
#include "qs_cuda.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <ctype.h>
#endif

#ifndef QS_SOURCE_REVISION
#define QS_SOURCE_REVISION "unknown"
#endif
#ifndef QS_SOURCE_DIRTY
#define QS_SOURCE_DIRTY "unknown"
#endif
#ifndef QS_BUILD_TYPE
#define QS_BUILD_TYPE "unknown"
#endif
#ifndef QS_COMPILER
#define QS_COMPILER "unknown"
#endif

static int cmp_double(const void *a, const void *b)
{
    const double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void summarize(const double *samples, int n, double *median, double *p95)
{
    double *ord = (double *)malloc((size_t)n * sizeof(double));
    if (!ord) { *median = 0.0; *p95 = 0.0; return; }
    memcpy(ord, samples, (size_t)n * sizeof(double));
    qsort(ord, (size_t)n, sizeof(double), cmp_double);
    *median = (n % 2 == 0) ? 0.5 * (ord[n / 2 - 1] + ord[n / 2]) : ord[n / 2];
    int idx95 = (int)ceil(0.95 * (double)n) - 1;
    if (idx95 < 0) idx95 = 0;
    if (idx95 >= n) idx95 = n - 1;
    *p95 = ord[idx95];
    free(ord);
}

static void fill_synthetic_seeds(uint8_t *seeds, size_t key_count, uint64_t seed)
{
    uint64_t st = seed ? seed : UINT64_C(0x2545f4914f6cdd1d);
    for (size_t i = 0U; i < key_count * 32U; i += 8U) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        uint64_t w = st * UINT64_C(2685821657736338717);
        for (size_t b = 0U; b < 8U; ++b) {
            seeds[i + b] = (uint8_t)(w >> (8U * b));
        }
    }
}

static void cpu_identity(char *model, size_t cap, long *cores)
{
    snprintf(model, cap, "unknown");
#if defined(__APPLE__)
    size_t len = cap;
    if (sysctlbyname("machdep.cpu.brand_string", model, &len, NULL, 0) != 0 || len == 0U)
        snprintf(model, cap, "unknown");
    int c = 0; len = sizeof(c);
    *cores = (sysctlbyname("hw.logicalcpu", &c, &len, NULL, 0) == 0 && c > 0) ? (long)c : 0;
#elif defined(__linux__)
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    *cores = c > 0 ? c : 0;
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof(line), f)) {
            char *colon = strchr(line, ':');
            if (!colon) continue;
            *colon = '\0';
            char *name = line;
            while (isspace((unsigned char)*name)) ++name;
            size_t nlen = strlen(name);
            while (nlen > 0U && isspace((unsigned char)name[nlen - 1U])) name[--nlen] = '\0';
            if (strcmp(name, "model name") == 0) {
                char *val = colon + 1;
                while (isspace((unsigned char)*val)) ++val;
                val[strcspn(val, "\r\n")] = '\0';
                snprintf(model, cap, "%s", val);
                break;
            }
        }
        fclose(f);
    }
#else
    *cores = 0;
#endif
}

static void write_metric_rows(FILE *csv, const char *method, int k, size_t key_count,
                              int threads, const char *metric, const double *samples,
                              int repeats, const char *cpu_model, long cores)
{
    double med = 0.0, p95 = 0.0;
    summarize(samples, repeats, &med, &p95);
    for (int rep = 0; rep < repeats; ++rep) {
        fprintf(csv, "%s,%d,%zu,%d,%s,synthetic,%d,%.6f,%.6f,%.6f,ok,\"%s\",%ld,%s,%s,%s,\"%s\"\n",
                method, k, key_count, threads, metric, rep, samples[rep], med, p95,
                cpu_model, cores, QS_SOURCE_REVISION, QS_SOURCE_DIRTY, QS_BUILD_TYPE, QS_COMPILER);
    }
}

int main(int argc, char **argv)
{
    const char *out_path = "results/mlkem-ek.csv";
    int quick = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--quick") == 0) quick = 1;
        else {
            fprintf(stderr, "Usage: %s [--output PATH] [--quick]\n", argv[0]);
            return 2;
        }
    }

    FILE *csv = fopen(out_path, "w");
    if (!csv) { perror("fopen output csv"); return 1; }
    fprintf(csv,
        "method,k,key_count,threads,metric,input_source,repeat,ms,median_ms,p95_ms,"
        "status,cpu_model,logical_cores,revision,dirty,build_type,compiler\n");
    fflush(csv);

    char cpu_model[256];
    long cores = 0;
    cpu_identity(cpu_model, sizeof(cpu_model), &cores);

    const int warmups = quick ? 1 : 5;
    const int repeats = quick ? 3 : 30;
    const int total = warmups + repeats;
    const size_t counts[] = {1U, 16U, 64U, 256U, 1024U, 4096U};
    const size_t n_counts = quick ? 2U : 6U;
    const int k_max = quick ? 2 : 4;

    double *h_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *m_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *x_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *e_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *t_s = (double *)malloc((size_t)repeats * sizeof(double));
    if (!h_s || !m_s || !x_s || !e_s || !t_s) return 1;

    int cuda_ok = 0;
#ifdef QS_HAVE_CUDA
    int dev_cnt = 0;
    if (qs_cuda_device_count(&dev_cnt) == 0 && dev_cnt > 0) cuda_ok = 1;
#endif

    for (int k = 2; k <= k_max; ++k) {
        const size_t ek_bytes = (size_t)k * 384U + 32U;
        for (size_t ci = 0U; ci < n_counts; ++ci) {
            const size_t key_count = counts[ci];
            uint8_t *seeds = (uint8_t *)malloc(key_count * 32U);
            uint8_t *ref_eks = (uint8_t *)malloc(key_count * ek_bytes);
            uint8_t *got_eks = (uint8_t *)malloc(key_count * ek_bytes);
            if (!seeds || !ref_eks || !got_eks) return 1;

            fill_synthetic_seeds(seeds, key_count, 0xEC2026ULL + (uint64_t)k + key_count);
            if (qs_mlkem_keygen_ek_batch_serial(seeds, key_count, k, ref_eks, NULL) != 0) return 1;

            /* 1. Serial */
            for (int r = 0; r < total; ++r) {
                qs_mlkem_ek_timing_t tm;
                if (qs_mlkem_keygen_ek_batch_serial(seeds, key_count, k, got_eks, &tm) != 0) return 1;
                if (r >= warmups) {
                    const int idx = r - warmups;
                    h_s[idx] = tm.cpu_hash_sample_ms;
                    m_s[idx] = tm.end_to_end_ms - tm.cpu_hash_sample_ms - tm.encode_ms;
                    x_s[idx] = 0.0;
                    e_s[idx] = tm.encode_ms;
                    t_s[idx] = tm.end_to_end_ms;
                }
            }
            write_metric_rows(csv, "serial_ek", k, key_count, 1, "hash_sample", h_s, repeats, cpu_model, cores);
            write_metric_rows(csv, "serial_ek", k, key_count, 1, "matvec", m_s, repeats, cpu_model, cores);
            write_metric_rows(csv, "serial_ek", k, key_count, 1, "transfer", x_s, repeats, cpu_model, cores);
            write_metric_rows(csv, "serial_ek", k, key_count, 1, "encoding", e_s, repeats, cpu_model, cores);
            write_metric_rows(csv, "serial_ek", k, key_count, 1, "end_to_end", t_s, repeats, cpu_model, cores);
            fflush(csv);

            /* 2. OpenMP */
#ifdef QS_HAVE_OPENMP
            const int th_list[] = {1, 2, 4, 8};
            for (size_t ti = 0U; ti < 4U; ++ti) {
                const int th = th_list[ti];
                if (qs_mlkem_keygen_ek_batch_openmp(seeds, key_count, k, got_eks, th, NULL) != 0 ||
                    memcmp(ref_eks, got_eks, key_count * ek_bytes) != 0) {
                    fprintf(stderr, "OpenMP ek mismatch k=%d keys=%zu th=%d\n", k, key_count, th);
                    return 1;
                }
                for (int r = 0; r < total; ++r) {
                    qs_mlkem_ek_timing_t tm;
                    if (qs_mlkem_keygen_ek_batch_openmp(seeds, key_count, k, got_eks, th, &tm) != 0) return 1;
                    if (r >= warmups) {
                        const int idx = r - warmups;
                        h_s[idx] = tm.cpu_hash_sample_ms;
                        m_s[idx] = tm.end_to_end_ms - tm.cpu_hash_sample_ms - tm.encode_ms;
                        x_s[idx] = 0.0;
                        e_s[idx] = tm.encode_ms;
                        t_s[idx] = tm.end_to_end_ms;
                    }
                }
                write_metric_rows(csv, "openmp_ek", k, key_count, th, "hash_sample", h_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "openmp_ek", k, key_count, th, "matvec", m_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "openmp_ek", k, key_count, th, "transfer", x_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "openmp_ek", k, key_count, th, "encoding", e_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "openmp_ek", k, key_count, th, "end_to_end", t_s, repeats, cpu_model, cores);
                fflush(csv);
            }
#endif

            /* 3. CUDA (reusing Stage 3 matvec with per_butterfly_smem + mod_q) */
#ifdef QS_HAVE_CUDA
            if (cuda_ok) {
                if (qs_mlkem_keygen_ek_batch_cuda(seeds, key_count, k, got_eks,
                        QS_MAP_PER_BUTTERFLY_SMEM, QS_RED_MOD_Q, NULL) != 0 ||
                    memcmp(ref_eks, got_eks, key_count * ek_bytes) != 0) {
                    fprintf(stderr, "CUDA ek mismatch k=%d keys=%zu\n", k, key_count);
                    return 1;
                }
                for (int r = 0; r < total; ++r) {
                    qs_mlkem_ek_timing_t tm;
                    if (qs_mlkem_keygen_ek_batch_cuda(seeds, key_count, k, got_eks,
                            QS_MAP_PER_BUTTERFLY_SMEM, QS_RED_MOD_Q, &tm) != 0) return 1;
                    if (r >= warmups) {
                        const int idx = r - warmups;
                        h_s[idx] = tm.cpu_hash_sample_ms;
                        m_s[idx] = tm.gpu_gen_ms + tm.gpu_compute_ms;
                        x_s[idx] = tm.gpu_transfer_ms;
                        e_s[idx] = tm.encode_ms;
                        t_s[idx] = tm.end_to_end_ms;
                    }
                }
                write_metric_rows(csv, "cuda_ek", k, key_count, 1, "hash_sample", h_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "cuda_ek", k, key_count, 1, "matvec", m_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "cuda_ek", k, key_count, 1, "transfer", x_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "cuda_ek", k, key_count, 1, "encoding", e_s, repeats, cpu_model, cores);
                write_metric_rows(csv, "cuda_ek", k, key_count, 1, "end_to_end", t_s, repeats, cpu_model, cores);
                fflush(csv);

#ifdef QS_HAVE_OPENMP
                const int omp_th[] = {1, 2, 4, 8};
                for (size_t ti = 0U; ti < 4U; ++ti) {
                    const int th = omp_th[ti];
                    if (qs_mlkem_keygen_ek_batch_cuda_openmp(seeds, key_count, k, got_eks,
                            QS_MAP_PER_BUTTERFLY_SMEM, QS_RED_MOD_Q, th, NULL) != 0 ||
                        memcmp(ref_eks, got_eks, key_count * ek_bytes) != 0) {
                        fprintf(stderr, "CUDA+OpenMP ek mismatch k=%d keys=%zu th=%d\n", k, key_count, th);
                        return 1;
                    }
                    for (int r = 0; r < total; ++r) {
                        qs_mlkem_ek_timing_t tm;
                        if (qs_mlkem_keygen_ek_batch_cuda_openmp(seeds, key_count, k, got_eks,
                                QS_MAP_PER_BUTTERFLY_SMEM, QS_RED_MOD_Q, th, &tm) != 0) return 1;
                        if (r >= warmups) {
                            const int idx = r - warmups;
                            h_s[idx] = tm.cpu_hash_sample_ms;
                            m_s[idx] = tm.gpu_gen_ms + tm.gpu_compute_ms;
                            x_s[idx] = tm.gpu_transfer_ms;
                            e_s[idx] = tm.encode_ms;
                            t_s[idx] = tm.end_to_end_ms;
                        }
                    }
                    write_metric_rows(csv, "cuda_ek_omp", k, key_count, th, "hash_sample", h_s, repeats, cpu_model, cores);
                    write_metric_rows(csv, "cuda_ek_omp", k, key_count, th, "matvec", m_s, repeats, cpu_model, cores);
                    write_metric_rows(csv, "cuda_ek_omp", k, key_count, th, "transfer", x_s, repeats, cpu_model, cores);
                    write_metric_rows(csv, "cuda_ek_omp", k, key_count, th, "encoding", e_s, repeats, cpu_model, cores);
                    write_metric_rows(csv, "cuda_ek_omp", k, key_count, th, "end_to_end", t_s, repeats, cpu_model, cores);
                    fflush(csv);
                }
#endif
            }
#endif

            free(seeds);
            free(ref_eks);
            free(got_eks);
        }
    }

    free(h_s); free(m_s); free(x_s); free(e_s); free(t_s);
    fclose(csv);
    printf("Saved ML-KEM ek benchmark CSV to %s (cuda=%s)\n", out_path, cuda_ok ? "enabled" : "disabled");
    return 0;
}
