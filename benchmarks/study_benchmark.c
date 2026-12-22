#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L

#include "qs_cuda.h"
#include "qs_matvec.h"
#include "qs_stage1.h"
#include "qs_stage2.h"
#include "qs_stage3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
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

int qs_study_gpu_info(char *gpu_model, size_t cap, int *cc_major, int *cc_minor,
                      int *runtime_ver, int *driver_ver);

static double now_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static int cmp_double(const void *a, const void *b)
{
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void summarize(const double *samples, int n, double *median, double *p95)
{
    double *ord = (double *)malloc((size_t)n * sizeof(double));
    if (!ord) {
        *median = 0.0;
        *p95 = 0.0;
        return;
    }
    memcpy(ord, samples, (size_t)n * sizeof(double));
    qsort(ord, (size_t)n, sizeof(double), cmp_double);
    if (n % 2 == 0) {
        *median = 0.5 * (ord[n / 2 - 1] + ord[n / 2]);
    } else {
        *median = ord[n / 2];
    }
    int idx95 = (int)ceil(0.95 * (double)n) - 1;
    if (idx95 < 0) idx95 = 0;
    if (idx95 >= n) idx95 = n - 1;
    *p95 = ord[idx95];
    free(ord);
}

static int results_equal(const qs_matvec_result_t *a, const qs_matvec_result_t *b,
                         size_t key_count, int k,
                         size_t *bad_key, int *bad_row, int *bad_coeff,
                         int *exp_val, int *got_val)
{
    for (size_t key = 0; key < key_count; ++key) {
        for (int row = 0; row < k; ++row) {
            for (int c = 0; c < 256; ++c) {
                if (a[key].value[row].coefficients[c] != b[key].value[row].coefficients[c]) {
                    if (bad_key) *bad_key = key;
                    if (bad_row) *bad_row = row;
                    if (bad_coeff) *bad_coeff = c;
                    if (exp_val) *exp_val = a[key].value[row].coefficients[c];
                    if (got_val) *got_val = b[key].value[row].coefficients[c];
                    return 0;
                }
            }
        }
    }
    return 1;
}

static void cpu_identity(char *model, size_t cap, long *cores)
{
    snprintf(model, cap, "unknown");
#if defined(__APPLE__)
    size_t len = cap;
    if (sysctlbyname("machdep.cpu.brand_string", model, &len, NULL, 0) != 0 || len == 0U) {
        snprintf(model, cap, "unknown");
    }
    int c = 0;
    len = sizeof(c);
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

typedef struct {
    int stage;      /* 0=all, 1=stage1, 3=stage3 */
    int mapping;    /* -1=all, 0=per_key, 1=per_poly, 2=per_butterfly, 3=baseline */
    int reduction;  /* -1=all, 0=mod_q, 1=barrett, 2=montgomery */
    int k;          /* 0=all, or 2,3,4 */
    size_t keys;    /* 0=all, or specific count */
    int quick;
    const char *output;
} opts_t;

static const char *map_name(int m)
{
    switch (m) {
    case 0: return "per_key";
    case 1: return "per_poly";
    case 2: return "per_butterfly_smem";
    case 3: return "baseline";
    default: return "unknown";
    }
}

static const char *red_name(int r)
{
    switch (r) {
    case 0: return "mod_q";
    case 1: return "barrett";
    case 2: return "montgomery";
    default: return "unknown";
    }
}

static void write_csv_row(FILE *f, const char *workload, const char *mapping,
                          const char *reduction, int k, size_t key_count,
                          const char *metric, const char *status,
                          double median_ms, double p95_ms,
                          int warmups, int repeats,
                          const char *cpu_model, long cores,
                          const char *gpu_model, int cc_maj, int cc_min,
                          int rt_ver, int drv_ver)
{
    fprintf(f, "%s,%s,%s,%d,%zu,%s,%s,%.6f,%.6f,%d,%d,\"%s\",%ld,\"%s\",%d.%d,%d,%d,%s,%s,%s,\"%s\"\n",
            workload, mapping, reduction, k, key_count, metric, status,
            median_ms, p95_ms, warmups, repeats,
            cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver,
            QS_SOURCE_REVISION, QS_SOURCE_DIRTY, QS_BUILD_TYPE, QS_COMPILER);
}

static void usage(void)
{
    fprintf(stderr,
        "Usage: qs_study_benchmark [--stage all|1|3] [--mapping all|baseline|per_key|per_poly|per_butterfly]\n"
        "                          [--reduction all|mod_q|barrett|montgomery] [--k all|2|3|4]\n"
        "                          [--keys all|1|16|64|256|1024|4096] [--quick] [--output PATH]\n");
}

int main(int argc, char **argv)
{
    opts_t opt = {0, -1, -1, 0, 0U, 0, "new_results/study.csv"};
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "all") == 0) opt.stage = 0;
            else if (strcmp(argv[i], "1") == 0) opt.stage = 1;
            else if (strcmp(argv[i], "3") == 0 || strcmp(argv[i], "ntt_domain") == 0) opt.stage = 3;
            else { usage(); return 2; }
        } else if (strcmp(argv[i], "--mapping") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "all") == 0) opt.mapping = -1;
            else if (strcmp(argv[i], "per_key") == 0) opt.mapping = 0;
            else if (strcmp(argv[i], "per_poly") == 0) opt.mapping = 1;
            else if (strcmp(argv[i], "per_butterfly") == 0) opt.mapping = 2;
            else if (strcmp(argv[i], "baseline") == 0) opt.mapping = 3;
            else { usage(); return 2; }
        } else if (strcmp(argv[i], "--reduction") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "all") == 0) opt.reduction = -1;
            else if (strcmp(argv[i], "mod_q") == 0) opt.reduction = 0;
            else if (strcmp(argv[i], "barrett") == 0) opt.reduction = 1;
            else if (strcmp(argv[i], "montgomery") == 0) opt.reduction = 2;
            else { usage(); return 2; }
        } else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            ++i;
            opt.k = (strcmp(argv[i], "all") == 0) ? 0 : atoi(argv[i]);
        } else if (strcmp(argv[i], "--keys") == 0 && i + 1 < argc) {
            ++i;
            opt.keys = (strcmp(argv[i], "all") == 0) ? 0U : (size_t)strtoull(argv[i], NULL, 10);
        } else if (strcmp(argv[i], "--quick") == 0) {
            opt.quick = 1;
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            opt.output = argv[++i];
        } else {
            usage();
            return 2;
        }
    }

    char cpu_model[256], gpu_model[256] = "none";
    long cores = 0;
    int cc_maj = 0, cc_min = 0, rt_ver = 0, drv_ver = 0;
    cpu_identity(cpu_model, sizeof(cpu_model), &cores);
    if (qs_study_gpu_info(gpu_model, sizeof(gpu_model), &cc_maj, &cc_min, &rt_ver, &drv_ver) != 0) {
        fprintf(stderr, "CUDA device required for qs_study_benchmark.\n");
        return 77;
    }

    FILE *csv = fopen(opt.output, "w");
    if (!csv) {
        perror("fopen output csv");
        return 1;
    }
    fprintf(csv,
        "workload,mapping,reduction,k,key_count,metric,status,median_ms,p95_ms,"
        "warmups,repeats,cpu_model,logical_cores,gpu_model,compute_capability,"
        "cuda_runtime,cuda_driver,revision,dirty,build_type,compiler\n");
    fflush(csv);

    const int warmups = opt.quick ? 1 : 5;
    const int repeats = opt.quick ? 3 : 30;
    const int total_runs = warmups + repeats;
    const size_t all_keys[] = {1U, 16U, 64U, 256U, 1024U, 4096U};
    const size_t n_keys = opt.quick ? 2U : 6U;
    const int k_min = (opt.k != 0) ? opt.k : 2;
    const int k_max = (opt.k != 0) ? opt.k : (opt.quick ? 2 : 4);

    double *gen_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *xfer_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *comp_s = (double *)malloc((size_t)repeats * sizeof(double));
    double *e2e_s = (double *)malloc((size_t)repeats * sizeof(double));
    if (!gen_s || !xfer_s || !comp_s || !e2e_s) return 1;

    /* ---------------- Stage 1 / Baseline Workload: t = A*s + e ---------------- */
    if (opt.stage == 0 || opt.stage == 1) {
        for (int k = k_min; k <= k_max; ++k) {
            for (size_t ki = 0; ki < n_keys; ++ki) {
                const size_t key_count = all_keys[ki];
                if (opt.keys != 0U && opt.keys != key_count) continue;

                qs_matvec_key_t *keys = (qs_matvec_key_t *)malloc(key_count * sizeof(qs_matvec_key_t));
                qs_matvec_result_t *ref = (qs_matvec_result_t *)malloc(key_count * sizeof(qs_matvec_result_t));
                qs_matvec_result_t *got = (qs_matvec_result_t *)malloc(key_count * sizeof(qs_matvec_result_t));
                if (!keys || !ref || !got) return 1;

                /* Reference outside timing */
                if (qs_matvec_generate(keys, key_count, k, 0x20260001ULL + (uint64_t)k) != 0 ||
                    qs_matvec_ntt(keys, key_count, ref) != 0) {
                    return 1;
                }

                for (int m = 0; m <= 3; ++m) {
                    if (opt.mapping != -1 && opt.mapping != m) continue;
                    for (int r = 0; r <= 2; ++r) {
                        if (opt.reduction != -1 && opt.reduction != r) continue;
                        if (m == 3 && r != 0) continue; /* Baseline only has mod_q */

                        int rc = 0;
                        if (m == 3) {
                            qs_cuda_matvec_timing_t t;
                            rc = qs_cuda_matvec_ntt(keys, key_count, got, &t);
                        } else {
                            qs_stage1_timing_t t;
                            rc = qs_cuda_matvec_mapping(keys, key_count, got,
                                    (qs_mapping_mode_t)m, (qs_reduction_mode_t)r, &t);
                        }

                        if (rc != 0) {
                            fprintf(stderr, "ERROR matvec_std %s %s k=%d keys=%zu: CUDA/runtime returned %d\n",
                                    map_name(m), red_name(r), k, key_count, rc);
                            write_csv_row(csv, "matvec_std", map_name(m), red_name(r), k, key_count,
                                          "end_to_end", "cuda_error", 0.0, 0.0, warmups, repeats,
                                          cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                            fflush(csv);
                            continue;
                        }
                        size_t bk = 0;
                        int br = 0, bc = 0, ev = 0, gv = 0;
                        if (!results_equal(ref, got, key_count, k, &bk, &br, &bc, &ev, &gv)) {
                            fprintf(stderr, "MISMATCH matvec_std %s %s k=%d keys=%zu: key=%zu row=%d coeff=%d exp=%d got=%d\n",
                                    map_name(m), red_name(r), k, key_count, bk, br, bc, ev, gv);
                            write_csv_row(csv, "matvec_std", map_name(m), red_name(r), k, key_count,
                                          "end_to_end", "mismatch", 0.0, 0.0, warmups, repeats,
                                          cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                            fflush(csv);
                            continue;
                        }

                        for (int run = 0; run < total_runs; ++run) {
                            const double g0 = now_ms();
                            qs_matvec_generate(keys, key_count, k, 0x20260001ULL + (uint64_t)k);
                            const double g1 = now_ms();
                            double xfer = 0.0, comp = 0.0, e2e = 0.0;
                            if (m == 3) {
                                qs_cuda_matvec_timing_t t;
                                qs_cuda_matvec_ntt(keys, key_count, got, &t);
                                xfer = t.host_to_device_ms + t.device_to_host_ms;
                                comp = t.device_compute_ms;
                                e2e = t.end_to_end_ms + (g1 - g0);
                            } else {
                                qs_stage1_timing_t t;
                                qs_cuda_matvec_mapping(keys, key_count, got,
                                    (qs_mapping_mode_t)m, (qs_reduction_mode_t)r, &t);
                                xfer = t.transfer_ms;
                                comp = t.compute_ms;
                                e2e = t.end_to_end_ms + (g1 - g0);
                            }
                            if (run >= warmups) {
                                const int idx = run - warmups;
                                gen_s[idx] = g1 - g0;
                                xfer_s[idx] = xfer;
                                comp_s[idx] = comp;
                                e2e_s[idx] = e2e;
                            }
                        }
                        double med, p95;
                        summarize(gen_s, repeats, &med, &p95);
                        write_csv_row(csv, "matvec_std", map_name(m), red_name(r), k, key_count,
                                      "generation", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        summarize(xfer_s, repeats, &med, &p95);
                        write_csv_row(csv, "matvec_std", map_name(m), red_name(r), k, key_count,
                                      "transfer", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        summarize(comp_s, repeats, &med, &p95);
                        write_csv_row(csv, "matvec_std", map_name(m), red_name(r), k, key_count,
                                      "compute", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        summarize(e2e_s, repeats, &med, &p95);
                        write_csv_row(csv, "matvec_std", map_name(m), red_name(r), k, key_count,
                                      "end_to_end", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        fflush(csv);
                    }
                }
                free(keys);
                free(ref);
                free(got);
            }
        }
    }

    /* ---------------- Stage 3 Workload: FIPS 203 SampleNTT + NTT-domain t = A o s + e ---------------- */
    if (opt.stage == 0 || opt.stage == 3) {
        for (int k = k_min; k <= k_max; ++k) {
            for (size_t ki = 0; ki < n_keys; ++ki) {
                const size_t key_count = all_keys[ki];
                if (opt.keys != 0U && opt.keys != key_count) continue;

                qs_matvec_ntt_domain_key_t *keys = (qs_matvec_ntt_domain_key_t *)malloc(
                    key_count * sizeof(qs_matvec_ntt_domain_key_t));
                qs_matvec_result_t *ref = (qs_matvec_result_t *)malloc(key_count * sizeof(qs_matvec_result_t));
                qs_matvec_result_t *got = (qs_matvec_result_t *)malloc(key_count * sizeof(qs_matvec_result_t));
                if (!keys || !ref || !got) return 1;

                if (qs_matvec_ntt_domain_generate(keys, key_count, k, 0x30300001ULL + (uint64_t)k) != 0 ||
                    qs_matvec_ntt_domain_cpu(keys, key_count, ref) != 0) {
                    return 1;
                }

                for (int m = 0; m <= 2; ++m) {
                    if (opt.mapping != -1 && opt.mapping != m) continue;
                    for (int r = 0; r <= 2; ++r) {
                        if (opt.reduction != -1 && opt.reduction != r) continue;

                        qs_stage3_timing_t t;
                        const int rc = qs_cuda_matvec_ntt_domain(keys, key_count, got,
                                (qs_mapping_mode_t)m, (qs_reduction_mode_t)r, &t);
                        if (rc != 0) {
                            fprintf(stderr, "ERROR ntt_domain_gen %s %s k=%d keys=%zu: CUDA/runtime returned %d\n",
                                    map_name(m), red_name(r), k, key_count, rc);
                            write_csv_row(csv, "ntt_domain_gen", map_name(m), red_name(r), k, key_count,
                                          "end_to_end", "cuda_error", 0.0, 0.0, warmups, repeats,
                                          cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                            fflush(csv);
                            continue;
                        }
                        size_t bk = 0;
                        int br = 0, bc = 0, ev = 0, gv = 0;
                        if (!results_equal(ref, got, key_count, k, &bk, &br, &bc, &ev, &gv)) {
                            fprintf(stderr, "MISMATCH ntt_domain_gen %s %s k=%d keys=%zu: key=%zu row=%d coeff=%d exp=%d got=%d\n",
                                    map_name(m), red_name(r), k, key_count, bk, br, bc, ev, gv);
                            write_csv_row(csv, "ntt_domain_gen", map_name(m), red_name(r), k, key_count,
                                          "end_to_end", "mismatch", 0.0, 0.0, warmups, repeats,
                                          cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                            fflush(csv);
                            continue;
                        }

                        for (int run = 0; run < total_runs; ++run) {
                            qs_cuda_matvec_ntt_domain(keys, key_count, got,
                                (qs_mapping_mode_t)m, (qs_reduction_mode_t)r, &t);
                            if (run >= warmups) {
                                const int idx = run - warmups;
                                gen_s[idx] = t.generation_ms;
                                xfer_s[idx] = t.transfer_ms;
                                comp_s[idx] = t.compute_ms;
                                e2e_s[idx] = t.end_to_end_ms;
                            }
                        }
                        double med, p95;
                        summarize(gen_s, repeats, &med, &p95);
                        write_csv_row(csv, "ntt_domain_gen", map_name(m), red_name(r), k, key_count,
                                      "generation", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        summarize(xfer_s, repeats, &med, &p95);
                        write_csv_row(csv, "ntt_domain_gen", map_name(m), red_name(r), k, key_count,
                                      "transfer", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        summarize(comp_s, repeats, &med, &p95);
                        write_csv_row(csv, "ntt_domain_gen", map_name(m), red_name(r), k, key_count,
                                      "compute", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        summarize(e2e_s, repeats, &med, &p95);
                        write_csv_row(csv, "ntt_domain_gen", map_name(m), red_name(r), k, key_count,
                                      "end_to_end", "ok", med, p95, warmups, repeats,
                                      cpu_model, cores, gpu_model, cc_maj, cc_min, rt_ver, drv_ver);
                        fflush(csv);
                    }
                }
                free(keys);
                free(ref);
                free(got);
            }
        }
    }

    free(gen_s);
    free(xfer_s);
    free(comp_s);
    free(e2e_s);
    fclose(csv);
    printf("Saved study CSV to %s\n", opt.output);
    return 0;
}
