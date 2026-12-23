#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 3, NC = 6, NM_FINAL = 8, NM_STUDY = 4, NR = 3, NM_EK = 4, NT = 4, NMET_EK = 5 };
static const int KS[NK] = {2, 3, 4};
static const int COUNTS[NC] = {1, 16, 64, 256, 1024, 4096};
static const char *STUDY_MAPS[NM_STUDY] = {"baseline", "per_key", "per_poly", "per_butterfly_smem"};
static const char *REDS[NR] = {"mod_q", "barrett", "montgomery"};
static const char *EK_METHODS[NM_EK] = {"serial_ek", "openmp_ek", "cuda_ek", "cuda_ek_omp"};
static const int THREADS[NT] = {1, 2, 4, 8};
static const char *EK_METRICS[NMET_EK] = {"hash_sample", "matvec", "transfer", "encoding", "end_to_end"};

typedef struct { int present; double med, p95; int th; } final_cell_t;
typedef struct {
    int present;
    double g_m, g_p, x_m, x_p, c_m, c_p, e_m, e_p;
} study_cell_t;
typedef struct {
    int present;
    double med[NMET_EK], p95[NMET_EK];
} ek_cell_t;

typedef struct {
    const char *path;
    long data_rows, ok_rows;
    char rev[32], dirty[32];
} csv_info_t;

static final_cell_t fgrid[NK][NC][NM_FINAL];
static study_cell_t s1grid[NK][NC][NM_STUDY][NR];
static study_cell_t s3grid[NK][NC][NM_STUDY][NR];
static ek_cell_t ekgrid[NK][NC][NM_EK][NT];

static int k_idx(int k) { for (int i = 0; i < NK; ++i) if (KS[i] == k) return i; return -1; }
static int c_idx(int c) { for (int i = 0; i < NC; ++i) if (COUNTS[i] == c) return i; return -1; }
static int m_idx(const char *m) { for (int i = 0; i < NM_STUDY; ++i) if (!strcmp(STUDY_MAPS[i], m)) return i; return -1; }
static int r_idx(const char *r) { for (int i = 0; i < NR; ++i) if (!strcmp(REDS[i], r)) return i; return -1; }
static int ek_m_idx(const char *m) { for (int i = 0; i < NM_EK; ++i) if (!strcmp(EK_METHODS[i], m)) return i; return -1; }
static int t_idx(int t) { for (int i = 0; i < NT; ++i) if (THREADS[i] == t) return i; return -1; }
static int ek_met_idx(const char *m) { for (int i = 0; i < NMET_EK; ++i) if (!strcmp(EK_METRICS[i], m)) return i; return -1; }

static int parse_csv(char *line, char **fields, int max_f)
{
    int n = 0; char *p = line;
    while (*p && n < max_f) {
        if (*p == '"') {
            ++p; fields[n++] = p;
            while (*p && !(*p == '"' && (p[1] == ',' || p[1] == '\r' || p[1] == '\n' || p[1] == '\0'))) ++p;
            if (*p == '"') *p++ = '\0';
            if (*p == ',') ++p;
        } else {
            fields[n++] = p;
            while (*p && *p != ',' && *p != '\r' && *p != '\n') ++p;
            if (*p == ',') *p++ = '\0'; else { *p = '\0'; break; }
        }
    }
    return n;
}

static void ingest_final(const char *path, int which, csv_info_t *info)
{
    info->path = path; info->data_rows = 0; info->ok_rows = 0;
    snprintf(info->rev, sizeof(info->rev), "not recorded");
    snprintf(info->dirty, sizeof(info->dirty), "not recorded");
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0; (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        info->data_rows++;
        char *a[20]; int n = parse_csv(line, a, 20);
        if (n < 15 || strcmp(a[10], "ok") != 0) continue;
        info->ok_rows++;
        if (!strcmp(info->rev, "not recorded")) {
            snprintf(info->rev, sizeof(info->rev), "%s", a[13]);
            snprintf(info->dirty, sizeof(info->dirty), "%s", a[14]);
        }
        int ki = k_idx(atoi(a[2])), ci = c_idx(atoi(a[3])), rank = atoi(a[4]), th = atoi(a[5]);
        if (ki < 0 || ci < 0) continue;
        double med = strtod(a[8], NULL) * 1000.0, p95 = strtod(a[9], NULL) * 1000.0;
        int mi = -1;
        if (which == 0) {
            if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "serial_ntt")) mi = 0;
            else if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "openmp_ntt")) {
                mi = 1;
                if (!fgrid[ki][ci][mi].present || med < fgrid[ki][ci][mi].med) {
                    fgrid[ki][ci][mi] = (final_cell_t){1, med, p95, th};
                }
                continue;
            }
            else if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "cuda_ntt")) mi = 2;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_ntt") && rank == 1) mi = 3;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_cuda_ntt") && rank == 1) mi = 4;
        } else if (which == 1) {
            /* Exclude openmp_ntt from 2-rank mpirun CSV (threads were restricted). */
            if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_ntt") && rank == 2) mi = 5;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_cuda_ntt") && rank == 2) mi = 6;
        } else if (which == 2) {
            if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "openacc_ntt")) mi = 7;
        }
        if (mi >= 0 && !fgrid[ki][ci][mi].present) fgrid[ki][ci][mi] = (final_cell_t){1, med, p95, th};
    }
    free(line); fclose(f);
}

static void ingest_study(const char *path, study_cell_t grid[NK][NC][NM_STUDY][NR], csv_info_t *info)
{
    info->path = path; info->data_rows = 0; info->ok_rows = 0;
    snprintf(info->rev, sizeof(info->rev), "not recorded");
    snprintf(info->dirty, sizeof(info->dirty), "not recorded");
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0; (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        info->data_rows++;
        char *a[24]; int n = parse_csv(line, a, 24);
        if (n < 21 || strcmp(a[6], "ok") != 0) continue;
        info->ok_rows++;
        if (!strcmp(info->rev, "not recorded")) {
            snprintf(info->rev, sizeof(info->rev), "%s", a[17]);
            snprintf(info->dirty, sizeof(info->dirty), "%s", a[18]);
        }
        int ki = k_idx(atoi(a[3])), ci = c_idx(atoi(a[4])), mi = m_idx(a[1]), ri = r_idx(a[2]);
        if (ki < 0 || ci < 0 || mi < 0 || ri < 0) continue;
        double med = strtod(a[7], NULL), p95 = strtod(a[8], NULL);
        study_cell_t *c = &grid[ki][ci][mi][ri]; c->present = 1;
        if (!strcmp(a[5], "generation")) { c->g_m = med; c->g_p = p95; }
        else if (!strcmp(a[5], "transfer")) { c->x_m = med; c->x_p = p95; }
        else if (!strcmp(a[5], "compute")) { c->c_m = med; c->c_p = p95; }
        else if (!strcmp(a[5], "end_to_end")) { c->e_m = med; c->e_p = p95; }
    }
    free(line); fclose(f);
}

static void ingest_ek(const char *path, csv_info_t *info)
{
    info->path = path; info->data_rows = 0; info->ok_rows = 0;
    snprintf(info->rev, sizeof(info->rev), "not recorded");
    snprintf(info->dirty, sizeof(info->dirty), "not recorded");
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0; (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        info->data_rows++;
        char *a[20]; int n = parse_csv(line, a, 20);
        if (n < 17 || strcmp(a[10], "ok") != 0) continue;
        info->ok_rows++;
        if (!strcmp(info->rev, "not recorded")) {
            snprintf(info->rev, sizeof(info->rev), "%s", a[13]);
            snprintf(info->dirty, sizeof(info->dirty), "%s", a[14]);
        }
        int mi = ek_m_idx(a[0]), ki = k_idx(atoi(a[1])), ci = c_idx(atoi(a[2]));
        int ti = t_idx(atoi(a[3])), meti = ek_met_idx(a[4]);
        if (mi < 0 || ki < 0 || ci < 0 || ti < 0 || meti < 0) continue;
        ek_cell_t *c = &ekgrid[ki][ci][mi][ti];
        c->present = 1;
        c->med[meti] = strtod(a[8], NULL);
        c->p95[meti] = strtod(a[9], NULL);
    }
    free(line); fclose(f);
}

int main(void)
{
    csv_info_t infos[6];
    ingest_final("final_results/matvec-all-ranks1.csv", 0, &infos[0]);
    ingest_final("final_results/matvec-all-ranks2.csv", 1, &infos[1]);
    ingest_final("final_results/matvec-openacc.csv", 2, &infos[2]);
    ingest_study("new_results/study-stage1.csv", s1grid, &infos[3]);
    ingest_study("new_results/study-stage3.csv", s3grid, &infos[4]);
    ingest_ek("new_results/mlkem-ek.csv", &infos[5]);

    printf("### CSV Inventory\n\n");
    printf("| File | Data Rows | `status=ok` Rows | Git Revision | Dirty |\n");
    printf("|---|---:|---:|---|---|\n");
    for (int i = 0; i < 6; ++i) {
        printf("| `%s` | %ld | %ld | `%s` | `%s` |\n",
               infos[i].path, infos[i].data_rows, infos[i].ok_rows, infos[i].rev, infos[i].dirty);
    }

    printf("\n### Result Set 1: Baseline `t = A*s + e` (`final_results/`, revision `da00628`, ms)\n\n");
    printf("Source: `final_results/matvec-all-ranks1.csv` (Serial, OpenMP best, CUDA, MPI 1r, MPI+CUDA 1r), `final_results/matvec-all-ranks2.csv` (MPI 2r, MPI+CUDA 2r; OpenMP rows excluded due to 2-rank `mpirun` thread restriction), `final_results/matvec-openacc.csv` (OpenACC, `git_dirty=unknown`).\n\n");
    printf("| k | Keys | Serial (med / p95) | OpenMP best (med / p95, th) | CUDA (med / p95) | MPI 1r (med / p95) | MPI+CUDA 1r (med / p95) | MPI 2r (med / p95) | MPI+CUDA 2r (med / p95) | OpenACC (med / p95) |\n");
    printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki) {
        for (int ci = 0; ci < NC; ++ci) {
            printf("| %d | %d", KS[ki], COUNTS[ci]);
            for (int mi = 0; mi < NM_FINAL; ++mi) {
                const final_cell_t *c = &fgrid[ki][ci][mi];
                if (mi == 1) printf(" | %.3f / %.3f (%d)", c->med, c->p95, c->th);
                else printf(" | %.3f / %.3f", c->med, c->p95);
            }
            printf(" |\n");
        }
    }

    printf("\n#### Baseline Speedup at 4096 Keys (relative to Serial median)\n\n");
    printf("| k | OpenMP best | CUDA | MPI 1r | MPI+CUDA 1r | MPI 2r | MPI+CUDA 2r | OpenACC |\n");
    printf("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki) {
        printf("| %d", KS[ki]);
        for (int mi = 1; mi < NM_FINAL; ++mi) {
            printf(" | %.2fx", fgrid[ki][5][0].med / fgrid[ki][5][mi].med);
        }
        printf(" |\n");
    }

    printf("\n### Result Set 2A: Optimisation Study Stage 1 & 2 (`new_results/study-stage1.csv`, revision `e5e8862`, ms)\n\n");
    printf("| k | Keys | Mapping | Reduction | Generation (CPU, med/p95) | Transfer (med/p95) | Compute (GPU, med/p95) | End-to-End (med/p95) |\n");
    printf("|---:|---:|---|---|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki)
        for (int ci = 0; ci < NC; ++ci)
            for (int mi = 0; mi < NM_STUDY; ++mi)
                for (int ri = 0; ri < NR; ++ri) {
                    const study_cell_t *c = &s1grid[ki][ci][mi][ri];
                    if (!c->present) continue;
                    printf("| %d | %d | %s | %s | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f |\n",
                           KS[ki], COUNTS[ci], STUDY_MAPS[mi], REDS[ri],
                           c->g_m, c->g_p, c->x_m, c->x_p, c->c_m, c->c_p, c->e_m, c->e_p);
                }

    printf("\n### Result Set 2B: Optimisation Study Stage 3 (`new_results/study-stage3.csv`, revision `e5e8862`, ms)\n\n");
    printf("| k | Keys | Mapping | Reduction | Generation (GPU SampleNTT, med/p95) | Transfer (med/p95) | Compute (GPU, med/p95) | End-to-End (med/p95) |\n");
    printf("|---:|---:|---|---|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki)
        for (int ci = 0; ci < NC; ++ci)
            for (int mi = 0; mi < NM_STUDY; ++mi)
                for (int ri = 0; ri < NR; ++ri) {
                    const study_cell_t *c = &s3grid[ki][ci][mi][ri];
                    if (!c->present) continue;
                    printf("| %d | %d | %s | %s | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f |\n",
                           KS[ki], COUNTS[ci], STUDY_MAPS[mi], REDS[ri],
                           c->g_m, c->g_p, c->x_m, c->x_p, c->c_m, c->c_p, c->e_m, c->e_p);
                }

    printf("\n### Result Set 3: ML-KEM `ek` Generation (`new_results/mlkem-ek.csv`, revision `5dd8006`, synthetic inputs, ms)\n\n");
    printf("| k | Keys | Method | Threads | Hash/Sample (med/p95) | Matvec (med/p95) | Transfer (med/p95) | Encoding (med/p95) | End-to-End (med/p95) |\n");
    printf("|---:|---:|---|---:|---:|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki)
        for (int ci = 0; ci < NC; ++ci)
            for (int mi = 0; mi < NM_EK; ++mi)
                for (int ti = 0; ti < NT; ++ti) {
                    const ek_cell_t *c = &ekgrid[ki][ci][mi][ti];
                    if (!c->present) continue;
                    printf("| %d | %d | %s | %d | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f |\n",
                           KS[ki], COUNTS[ci], EK_METHODS[mi], THREADS[ti],
                           c->med[0], c->p95[0], c->med[1], c->p95[1],
                           c->med[2], c->p95[2], c->med[3], c->p95[3],
                           c->med[4], c->p95[4]);
                }

    printf("\n#### ML-KEM `ek` Speedup at 4096 Keys (best thread count per method, relative to `serial_ek`)\n\n");
    printf("| k | `serial_ek` (ms) | `openmp_ek` best (ms, th, speedup) | `cuda_ek` (ms, speedup) | `cuda_ek_omp` best (ms, th, speedup) |\n");
    printf("|---:|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki) {
        double ser = ekgrid[ki][5][0][0].med[4];
        double omp_b = 1e99; int omp_t = 1;
        double cu_omp_b = 1e99; int cu_omp_t = 1;
        for (int ti = 0; ti < NT; ++ti) {
            if (ekgrid[ki][5][1][ti].present && ekgrid[ki][5][1][ti].med[4] < omp_b) {
                omp_b = ekgrid[ki][5][1][ti].med[4]; omp_t = THREADS[ti];
            }
            if (ekgrid[ki][5][3][ti].present && ekgrid[ki][5][3][ti].med[4] < cu_omp_b) {
                cu_omp_b = ekgrid[ki][5][3][ti].med[4]; cu_omp_t = THREADS[ti];
            }
        }
        double cu = ekgrid[ki][5][2][0].med[4];
        printf("| %d | %.3f | %.3f (%d th, %.2fx) | %.3f (%.2fx) | %.3f (%d th, %.2fx) |\n",
               KS[ki], ser, omp_b, omp_t, ser / omp_b, cu, ser / cu, cu_omp_b, cu_omp_t, ser / cu_omp_b);
    }
    return 0;
}
