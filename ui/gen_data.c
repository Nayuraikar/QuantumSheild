#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 3, NC = 6, NM = 8 };

static const int KS[NK] = {2, 3, 4};
static const int COUNTS[NC] = {1, 16, 64, 256, 1024, 4096};
static const char *METHOD_KEYS[NM] = {
    "serial", "openmp", "cuda", "mpi_1", "mpi_cuda_1", "mpi_2", "mpi_cuda_2", "openacc"
};

typedef struct {
    int present;
    double median_ms;
    double p95_ms;
} metric_val_t;

typedef struct {
    int present;
    double median_ms;
    double p95_ms;
    int threads;
    /* Breakdown metrics (only populated where recorded in CSV) */
    metric_val_t compute;
    metric_val_t transfer;
    metric_val_t h2d;
    metric_val_t d2h;
    metric_val_t packing;
    metric_val_t unpacking;
    metric_val_t host_allocation;
    metric_val_t device_allocation;
    metric_val_t free_time;
    metric_val_t communication;
    metric_val_t cuda_runtime;
    metric_val_t mpi_control;
} cell_t;

typedef struct {
    int populated;
    char cpu_model[128];
    int logical_cores;
    char git_commit[64];
    char git_dirty[32];
    char build_type[32];
    char compiler[64];
    char compiler_flags[512];
} meta_t;

static cell_t grid[NK][NC][NM];
static meta_t meta_general;
static meta_t meta_openacc;

static int k_idx(int k) {
    for (int i = 0; i < NK; ++i) {
        if (KS[i] == k) return i;
    }
    return -1;
}

static int c_idx(int c) {
    for (int i = 0; i < NC; ++i) {
        if (COUNTS[i] == c) return i;
    }
    return -1;
}

/* Parse CSV line respecting double-quoted fields. */
static int parse_csv_line(char *line, char **fields, int max_fields) {
    int count = 0;
    char *p = line;
    while (*p != '\0' && count < max_fields) {
        if (*p == '"') {
            p++;
            fields[count++] = p;
            while (*p != '\0' && !(*p == '"' && (p[1] == ',' || p[1] == '\r' || p[1] == '\n' || p[1] == '\0'))) {
                p++;
            }
            if (*p == '"') {
                *p = '\0';
                p++;
            }
            if (*p == ',') p++;
        } else {
            fields[count++] = p;
            while (*p != '\0' && *p != ',' && *p != '\r' && *p != '\n') {
                p++;
            }
            if (*p == ',') {
                *p = '\0';
                p++;
            } else {
                *p = '\0';
                break;
            }
        }
    }
    return count;
}

static void record_meta(meta_t *m, char **a, int n) {
    if (m->populated || n < 18) return;
    snprintf(m->cpu_model, sizeof(m->cpu_model), "%s", a[11]);
    m->logical_cores = atoi(a[12]);
    snprintf(m->git_commit, sizeof(m->git_commit), "%s", a[13]);
    snprintf(m->git_dirty, sizeof(m->git_dirty), "%s", a[14]);
    snprintf(m->build_type, sizeof(m->build_type), "%s", a[15]);
    snprintf(m->compiler, sizeof(m->compiler), "%s", a[16]);
    snprintf(m->compiler_flags, sizeof(m->compiler_flags), "%s", a[17]);
    m->populated = 1;
}

static void set_metric(metric_val_t *mv, double med_ms, double p95_ms) {
    if (!mv->present) {
        mv->present = 1;
        mv->median_ms = med_ms;
        mv->p95_ms = p95_ms;
    }
}

/* source: 0 = ranks1, 1 = ranks2, 2 = openacc */
static void ingest_csv(const char *path, int source) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "Cannot open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    char *line = NULL;
    size_t cap = 0;
    if (getline(&line, &cap, f) < 0) {
        free(line);
        fclose(f);
        return;
    }
    while (getline(&line, &cap, f) > 0) {
        char *a[24];
        int n = parse_csv_line(line, a, 24);
        if (n < 11 || strcmp(a[10], "ok") != 0) continue;

        if (source == 0) record_meta(&meta_general, a, n);
        if (source == 2) record_meta(&meta_openacc, a, n);

        const char *method = a[0];
        const char *metric = a[1];
        int ki = k_idx(atoi(a[2]));
        int ci = c_idx(atoi(a[3]));
        int rank = atoi(a[4]);
        int th = atoi(a[5]);
        if (ki < 0 || ci < 0) continue;

        double med_ms = strtod(a[8], NULL) * 1000.0;
        double p95_ms = strtod(a[9], NULL) * 1000.0;

        int mi = -1;
        if (source == 0) {
            if (strcmp(method, "serial_ntt") == 0) mi = 0;
            else if (strcmp(method, "openmp_ntt") == 0) mi = 1;
            else if (strcmp(method, "cuda_ntt") == 0) mi = 2;
            else if (strcmp(method, "mpi_ntt") == 0 && rank == 1) mi = 3;
            else if (strcmp(method, "mpi_cuda_ntt") == 0 && rank == 1) mi = 4;
        } else if (source == 1) {
            if (strcmp(method, "mpi_ntt") == 0 && rank == 2) mi = 5;
            else if (strcmp(method, "mpi_cuda_ntt") == 0 && rank == 2) mi = 6;
        } else if (source == 2) {
            if (strcmp(method, "openacc_ntt") == 0) mi = 7;
        }
        if (mi < 0) continue;

        cell_t *cell = &grid[ki][ci][mi];
        if (mi == 1) {
            /* OpenMP: select lowest recorded median thread count per (k, key_count) */
            if (strcmp(metric, "end_to_end") == 0) {
                if (!cell->present || med_ms < cell->median_ms) {
                    cell->present = 1;
                    cell->median_ms = med_ms;
                    cell->p95_ms = p95_ms;
                    cell->threads = th;
                }
            }
            continue;
        }

        int is_primary = 0;
        if ((mi == 0 || mi == 2 || mi == 7) && strcmp(metric, "end_to_end") == 0) is_primary = 1;
        if ((mi == 3 || mi == 4 || mi == 5 || mi == 6) && strcmp(metric, "total") == 0) is_primary = 1;

        if (is_primary) {
            if (!cell->present) {
                cell->present = 1;
                cell->median_ms = med_ms;
                cell->p95_ms = p95_ms;
                cell->threads = th;
            }
        } else if (strcmp(metric, "compute") == 0) {
            set_metric(&cell->compute, med_ms, p95_ms);
        } else if (strcmp(metric, "transfer") == 0) {
            set_metric(&cell->transfer, med_ms, p95_ms);
        } else if (strcmp(metric, "h2d") == 0) {
            set_metric(&cell->h2d, med_ms, p95_ms);
        } else if (strcmp(metric, "d2h") == 0) {
            set_metric(&cell->d2h, med_ms, p95_ms);
        } else if (strcmp(metric, "packing") == 0) {
            set_metric(&cell->packing, med_ms, p95_ms);
        } else if (strcmp(metric, "unpacking") == 0) {
            set_metric(&cell->unpacking, med_ms, p95_ms);
        } else if (strcmp(metric, "host_allocation") == 0) {
            set_metric(&cell->host_allocation, med_ms, p95_ms);
        } else if (strcmp(metric, "device_allocation") == 0) {
            set_metric(&cell->device_allocation, med_ms, p95_ms);
        } else if (strcmp(metric, "free") == 0) {
            set_metric(&cell->free_time, med_ms, p95_ms);
        } else if (strcmp(metric, "communication") == 0) {
            set_metric(&cell->communication, med_ms, p95_ms);
        } else if (strcmp(metric, "cuda_runtime") == 0) {
            set_metric(&cell->cuda_runtime, med_ms, p95_ms);
        } else if (strcmp(metric, "mpi_control") == 0) {
            set_metric(&cell->mpi_control, med_ms, p95_ms);
        }
    }
    free(line);
    fclose(f);
}

static void print_js_str(FILE *out, const char *s) {
    fputc('"', out);
    for (const char *p = s; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') fputc('\\', out);
        fputc(*p, out);
    }
    fputc('"', out);
}

static void print_meta(FILE *out, const char *name, const meta_t *m) {
    fprintf(out, "    %s: {\n", name);
    fprintf(out, "      cpu_model: "); print_js_str(out, m->cpu_model); fprintf(out, ",\n");
    fprintf(out, "      logical_cores: %d,\n", m->logical_cores);
    fprintf(out, "      git_commit: "); print_js_str(out, m->git_commit); fprintf(out, ",\n");
    fprintf(out, "      git_dirty: "); print_js_str(out, m->git_dirty); fprintf(out, ",\n");
    fprintf(out, "      build_type: "); print_js_str(out, m->build_type); fprintf(out, ",\n");
    fprintf(out, "      compiler: "); print_js_str(out, m->compiler); fprintf(out, ",\n");
    fprintf(out, "      compiler_flags: "); print_js_str(out, m->compiler_flags); fprintf(out, "\n");
    fprintf(out, "    }");
}

static void print_bd(FILE *out, const char *name, const metric_val_t *mv, int *first) {
    if (!mv->present) return;
    if (!*first) fprintf(out, ", ");
    *first = 0;
    fprintf(out, "%s: { median_ms: %.6f, p95_ms: %.6f }", name, mv->median_ms, mv->p95_ms);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s ranks1.csv ranks2.csv openacc.csv out.js\n", argv[0]);
        return 2;
    }
    ingest_csv(argv[1], 0);
    ingest_csv(argv[2], 1);
    ingest_csv(argv[3], 2);

    FILE *out = fopen(argv[4], "w");
    if (!out) {
        fprintf(stderr, "Cannot write %s: %s\n", argv[4], strerror(errno));
        return 1;
    }

    fprintf(out, "// Auto-generated by ui/gen_data.c from final_results/*.csv. Do not edit manually.\n");
    fprintf(out, "window.QS_DATA = {\n");
    fprintf(out, "  ks: [2, 3, 4],\n");
    fprintf(out, "  key_counts: [1, 16, 64, 256, 1024, 4096],\n");
    fprintf(out, "  meta: {\n");
    print_meta(out, "general", &meta_general);
    fprintf(out, ",\n");
    print_meta(out, "openacc", &meta_openacc);
    fprintf(out, "\n  },\n");

    fprintf(out, "  results: {\n");
    for (int ki = 0; ki < NK; ++ki) {
        fprintf(out, "    \"%d\": {\n", KS[ki]);
        for (int ci = 0; ci < NC; ++ci) {
            fprintf(out, "      \"%d\": {\n", COUNTS[ci]);
            for (int mi = 0; mi < NM; ++mi) {
                const cell_t *c = &grid[ki][ci][mi];
                fprintf(out, "        \"%s\": { median_ms: %.6f, p95_ms: %.6f",
                        METHOD_KEYS[mi], c->median_ms, c->p95_ms);
                if (mi == 1) {
                    fprintf(out, ", threads: %d", c->threads);
                }
                int has_bd = c->compute.present || c->transfer.present || c->h2d.present ||
                             c->d2h.present || c->packing.present || c->unpacking.present ||
                             c->host_allocation.present || c->device_allocation.present ||
                             c->free_time.present || c->communication.present ||
                             c->cuda_runtime.present || c->mpi_control.present;
                if (has_bd) {
                    int first = 1;
                    fprintf(out, ", breakdown: { ");
                    print_bd(out, "compute", &c->compute, &first);
                    print_bd(out, "transfer", &c->transfer, &first);
                    print_bd(out, "h2d", &c->h2d, &first);
                    print_bd(out, "d2h", &c->d2h, &first);
                    print_bd(out, "packing", &c->packing, &first);
                    print_bd(out, "unpacking", &c->unpacking, &first);
                    print_bd(out, "host_allocation", &c->host_allocation, &first);
                    print_bd(out, "device_allocation", &c->device_allocation, &first);
                    print_bd(out, "free", &c->free_time, &first);
                    print_bd(out, "communication", &c->communication, &first);
                    print_bd(out, "cuda_runtime", &c->cuda_runtime, &first);
                    print_bd(out, "mpi_control", &c->mpi_control, &first);
                    fprintf(out, " }");
                }
                fprintf(out, " }%s\n", (mi + 1 < NM) ? "," : "");
            }
            fprintf(out, "      }%s\n", (ci + 1 < NC) ? "," : "");
        }
        fprintf(out, "    }%s\n", (ki + 1 < NK) ? "," : "");
    }
    fprintf(out, "  }\n");
    fprintf(out, "};\n");
    fclose(out);
    return 0;
}
