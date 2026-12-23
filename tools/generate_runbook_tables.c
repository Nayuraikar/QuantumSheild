#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 3, NC = 6, NM_FINAL = 8, NM_STUDY = 4, NR = 3 };
static const int KS[NK] = {2, 3, 4};
static const int COUNTS[NC] = {1, 16, 64, 256, 1024, 4096};
static const char *STUDY_MAPS[NM_STUDY] = {
    "baseline", "per_key", "per_poly", "per_butterfly_smem"
};
static const char *REDS[NR] = {"mod_q", "barrett", "montgomery"};

typedef struct {
    int present;
    double med_ms;
    double p95_ms;
    int threads;
} final_cell_t;

typedef struct {
    int present;
    double gen_med, gen_p95;
    double xfer_med, xfer_p95;
    double comp_med, comp_p95;
    double e2e_med, e2e_p95;
} study_cell_t;

typedef struct {
    const char *path;
    long data_rows;
    long ok_rows;
    long dropped_rows;
} csv_stats_t;

static final_cell_t fgrid[NK][NC][NM_FINAL];
static study_cell_t s1grid[NK][NC][NM_STUDY][NR];
static study_cell_t s3grid[NK][NC][NM_STUDY][NR];

static int k_idx(int k) { for (int i = 0; i < NK; ++i) if (KS[i] == k) return i; return -1; }
static int c_idx(int c) { for (int i = 0; i < NC; ++i) if (COUNTS[i] == c) return i; return -1; }
static int m_idx(const char *m) { for (int i = 0; i < NM_STUDY; ++i) if (strcmp(STUDY_MAPS[i], m) == 0) return i; return -1; }
static int r_idx(const char *r) { for (int i = 0; i < NR; ++i) if (strcmp(REDS[i], r) == 0) return i; return -1; }

static int parse_csv(char *line, char **fields, int max_f)
{
    int n = 0;
    char *p = line;
    while (*p && n < max_f) {
        if (*p == '"') {
            ++p;
            fields[n++] = p;
            while (*p && !(*p == '"' && (p[1] == ',' || p[1] == '\r' || p[1] == '\n' || p[1] == '\0'))) ++p;
            if (*p == '"') *p++ = '\0';
            if (*p == ',') ++p;
        } else {
            fields[n++] = p;
            while (*p && *p != ',' && *p != '\r' && *p != '\n') ++p;
            if (*p == ',') *p++ = '\0';
            else { *p = '\0'; break; }
        }
    }
    return n;
}

static void ingest_final(const char *path, int which, csv_stats_t *st)
{
    st->path = path;
    st->data_rows = 0;
    st->ok_rows = 0;
    st->dropped_rows = 0;
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    char *line = NULL;
    size_t cap = 0;
    (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        st->data_rows++;
        char *a[20];
        int n = parse_csv(line, a, 20);
        if (n < 11 || strcmp(a[10], "ok") != 0) {
            st->dropped_rows++;
            continue;
        }
        st->ok_rows++;
        int ki = k_idx(atoi(a[2]));
        int ci = c_idx(atoi(a[3]));
        int rank = atoi(a[4]);
        int th = atoi(a[5]);
        if (ki < 0 || ci < 0) continue;
        double med = strtod(a[8], NULL) * 1000.0;
        double p95 = strtod(a[9], NULL) * 1000.0;
        int mi = -1;
        if (which == 0) {
            if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "serial_ntt")) mi = 0;
            else if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "openmp_ntt")) {
                mi = 1;
                if (!fgrid[ki][ci][mi].present || med < fgrid[ki][ci][mi].med_ms) {
                    fgrid[ki][ci][mi].present = 1;
                    fgrid[ki][ci][mi].med_ms = med;
                    fgrid[ki][ci][mi].p95_ms = p95;
                    fgrid[ki][ci][mi].threads = th;
                }
                continue;
            }
            else if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "cuda_ntt")) mi = 2;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_ntt") && rank == 1) mi = 3;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_cuda_ntt") && rank == 1) mi = 4;
        } else if (which == 1) {
            if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_ntt") && rank == 2) mi = 5;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_cuda_ntt") && rank == 2) mi = 6;
        } else if (which == 2) {
            if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "openacc_ntt")) mi = 7;
        }
        if (mi >= 0 && !fgrid[ki][ci][mi].present) {
            fgrid[ki][ci][mi].present = 1;
            fgrid[ki][ci][mi].med_ms = med;
            fgrid[ki][ci][mi].p95_ms = p95;
        }
    }
    free(line);
    fclose(f);
}

static void ingest_study(const char *path, study_cell_t grid[NK][NC][NM_STUDY][NR], csv_stats_t *st)
{
    st->path = path;
    st->data_rows = 0;
    st->ok_rows = 0;
    st->dropped_rows = 0;
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    char *line = NULL;
    size_t cap = 0;
    (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        st->data_rows++;
        char *a[24];
        int n = parse_csv(line, a, 24);
        if (n < 21 || strcmp(a[6], "ok") != 0) {
            st->dropped_rows++;
            continue;
        }
        st->ok_rows++;
        int ki = k_idx(atoi(a[3]));
        int ci = c_idx(atoi(a[4]));
        int mi = m_idx(a[1]);
        int ri = r_idx(a[2]);
        if (ki < 0 || ci < 0 || mi < 0 || ri < 0) continue;
        double med = strtod(a[7], NULL);
        double p95 = strtod(a[8], NULL);
        study_cell_t *c = &grid[ki][ci][mi][ri];
        c->present = 1;
        if (!strcmp(a[5], "generation")) { c->gen_med = med; c->gen_p95 = p95; }
        else if (!strcmp(a[5], "transfer")) { c->xfer_med = med; c->xfer_p95 = p95; }
        else if (!strcmp(a[5], "compute")) { c->comp_med = med; c->comp_p95 = p95; }
        else if (!strcmp(a[5], "end_to_end")) { c->e2e_med = med; c->e2e_p95 = p95; }
    }
    free(line);
    fclose(f);
}

int main(void)
{
    csv_stats_t stats[5];
    ingest_final("final_results/matvec-all-ranks1.csv", 0, &stats[0]);
    ingest_final("final_results/matvec-all-ranks2.csv", 1, &stats[1]);
    ingest_final("final_results/matvec-openacc.csv", 2, &stats[2]);
    ingest_study("new_results/study-stage1.csv", s1grid, &stats[3]);
    ingest_study("new_results/study-stage3.csv", s3grid, &stats[4]);

    printf("### CSV Row-Count Verification\n\n");
    printf("| File | Data Rows | `status=ok` Rows | Dropped / Non-ok Rows |\n");
    printf("|---|---:|---:|---:|\n");
    long tot_data = 0, tot_ok = 0, tot_drop = 0;
    for (int i = 0; i < 5; ++i) {
        printf("| `%s` | %ld | %ld | %ld |\n",
               stats[i].path, stats[i].data_rows, stats[i].ok_rows, stats[i].dropped_rows);
        tot_data += stats[i].data_rows;
        tot_ok += stats[i].ok_rows;
        tot_drop += stats[i].dropped_rows;
    }
    printf("| **Total** | **%ld** | **%ld** | **%ld** |\n\n", tot_data, tot_ok, tot_drop);

    printf("### Result Set 1: `final_results/` (Baseline Implementations, ms)\n\n");
    printf("All times in milliseconds (`median / p95`). OpenMP selects the lowest median thread count per `(k, keys)`.\n\n");
    printf("| k | Keys | Serial (med / p95) | OpenMP best (med / p95, th) | CUDA (med / p95) | MPI 1r (med / p95) | MPI+CUDA 1r (med / p95) | MPI 2r (med / p95) | MPI+CUDA 2r (med / p95) | OpenACC (med / p95) |\n");
    printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki) {
        for (int ci = 0; ci < NC; ++ci) {
            printf("| %d | %d", KS[ki], COUNTS[ci]);
            for (int mi = 0; mi < NM_FINAL; ++mi) {
                const final_cell_t *c = &fgrid[ki][ci][mi];
                if (mi == 1) {
                    printf(" | %.3f / %.3f (%d)", c->med_ms, c->p95_ms, c->threads);
                } else {
                    printf(" | %.3f / %.3f", c->med_ms, c->p95_ms);
                }
            }
            printf(" |\n");
        }
    }

    printf("\n### Result Set 2A: `new_results/study-stage1.csv` (`matvec_std`, ms)\n\n");
    printf("All values are `median / p95` in milliseconds.\n\n");
    printf("| k | Keys | Mapping | Reduction | Generation (CPU) | Transfer | Compute (GPU) | End-to-End |\n");
    printf("|---:|---:|---|---|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki) {
        for (int ci = 0; ci < NC; ++ci) {
            for (int mi = 0; mi < NM_STUDY; ++mi) {
                for (int ri = 0; ri < NR; ++ri) {
                    const study_cell_t *c = &s1grid[ki][ci][mi][ri];
                    if (!c->present) continue;
                    printf("| %d | %d | %s | %s | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f |\n",
                           KS[ki], COUNTS[ci], STUDY_MAPS[mi], REDS[ri],
                           c->gen_med, c->gen_p95,
                           c->xfer_med, c->xfer_p95,
                           c->comp_med, c->comp_p95,
                           c->e2e_med, c->e2e_p95);
                }
            }
        }
    }

    printf("\n### Result Set 2B: `new_results/study-stage3.csv` (`ntt_domain_gen`, ms)\n\n");
    printf("All values are `median / p95` in milliseconds.\n\n");
    printf("| k | Keys | Mapping | Reduction | Generation (GPU SampleNTT) | Transfer | Compute (GPU) | End-to-End |\n");
    printf("|---:|---:|---|---|---:|---:|---:|---:|\n");
    for (int ki = 0; ki < NK; ++ki) {
        for (int ci = 0; ci < NC; ++ci) {
            for (int mi = 0; mi < NM_STUDY; ++mi) {
                for (int ri = 0; ri < NR; ++ri) {
                    const study_cell_t *c = &s3grid[ki][ci][mi][ri];
                    if (!c->present) continue;
                    printf("| %d | %d | %s | %s | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f | %.3f / %.3f |\n",
                           KS[ki], COUNTS[ci], STUDY_MAPS[mi], REDS[ri],
                           c->gen_med, c->gen_p95,
                           c->xfer_med, c->xfer_p95,
                           c->comp_med, c->comp_p95,
                           c->e2e_med, c->e2e_p95);
                }
            }
        }
    }
    return 0;
}
