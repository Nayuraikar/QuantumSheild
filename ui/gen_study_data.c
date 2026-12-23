#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NK = 3, NC = 6, NM = 4, NR = 3 };
static const int KS[NK] = {2, 3, 4};
static const int COUNTS[NC] = {1, 16, 64, 256, 1024, 4096};
static const char *MAPS[NM] = {"baseline", "per_key", "per_poly", "per_butterfly_smem"};
static const char *REDS[NR] = {"mod_q", "barrett", "montgomery"};

typedef struct {
    int present;
    double med;
    double p95;
} mv_t;

typedef struct {
    int present;
    mv_t gen, xfer, comp, e2e;
} cell_t;

static cell_t s1[NK][NC][NM][NR];
static cell_t s3[NK][NC][NM][NR];

static char g_cpu[128] = "unknown", g_gpu[128] = "unknown", g_cc[32] = "unknown";
static char g_rev[32] = "unknown", g_comp[64] = "unknown", g_bt[32] = "unknown";
static int g_cores = 0, g_rt = 0, g_drv = 0, g_warm = 0, g_rep = 0;

static int k_idx(int k) { for (int i = 0; i < NK; ++i) if (KS[i] == k) return i; return -1; }
static int c_idx(int c) { for (int i = 0; i < NC; ++i) if (COUNTS[i] == c) return i; return -1; }
static int m_idx(const char *m) { for (int i = 0; i < NM; ++i) if (strcmp(MAPS[i], m) == 0) return i; return -1; }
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

static void ingest(const char *path, cell_t grid[NK][NC][NM][NR])
{
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno)); exit(1); }
    char *line = NULL;
    size_t cap = 0;
    (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        char *a[24];
        int n = parse_csv(line, a, 24);
        if (n < 21 || strcmp(a[6], "ok") != 0) continue;
        if (g_warm == 0) {
            g_warm = atoi(a[9]); g_rep = atoi(a[10]);
            snprintf(g_cpu, sizeof(g_cpu), "%s", a[11]); g_cores = atoi(a[12]);
            snprintf(g_gpu, sizeof(g_gpu), "%s", a[13]); snprintf(g_cc, sizeof(g_cc), "%s", a[14]);
            g_rt = atoi(a[15]); g_drv = atoi(a[16]);
            snprintf(g_rev, sizeof(g_rev), "%s", a[17]); snprintf(g_bt, sizeof(g_bt), "%s", a[19]);
            snprintf(g_comp, sizeof(g_comp), "%s", a[20]);
        }
        int ki = k_idx(atoi(a[3])), ci = c_idx(atoi(a[4]));
        int mi = m_idx(a[1]), ri = r_idx(a[2]);
        if (ki < 0 || ci < 0 || mi < 0 || ri < 0) continue;
        double med = strtod(a[7], NULL), p95 = strtod(a[8], NULL);
        cell_t *c = &grid[ki][ci][mi][ri];
        c->present = 1;
        mv_t *mv = NULL;
        if (strcmp(a[5], "generation") == 0) mv = &c->gen;
        else if (strcmp(a[5], "transfer") == 0) mv = &c->xfer;
        else if (strcmp(a[5], "compute") == 0) mv = &c->comp;
        else if (strcmp(a[5], "end_to_end") == 0) mv = &c->e2e;
        if (mv) { mv->present = 1; mv->med = med; mv->p95 = p95; }
    }
    free(line);
    fclose(f);
}

static void emit_workload(FILE *out, const char *name, cell_t grid[NK][NC][NM][NR])
{
    fprintf(out, "    %s: {\n", name);
    for (int ki = 0; ki < NK; ++ki) {
        fprintf(out, "      \"%d\": {\n", KS[ki]);
        for (int ci = 0; ci < NC; ++ci) {
            fprintf(out, "        \"%d\": {\n", COUNTS[ci]);
            int first_entry = 1;
            for (int mi = 0; mi < NM; ++mi) {
                for (int ri = 0; ri < NR; ++ri) {
                    const cell_t *c = &grid[ki][ci][mi][ri];
                    if (!c->present) continue;
                    if (!first_entry) fprintf(out, ",\n");
                    first_entry = 0;
                    fprintf(out,
                        "          \"%s__%s\": { mapping: \"%s\", reduction: \"%s\", "
                        "generation_ms: %.6f, transfer_ms: %.6f, compute_ms: %.6f, end_to_end_ms: %.6f, "
                        "compute_p95_ms: %.6f, end_to_end_p95_ms: %.6f }",
                        MAPS[mi], REDS[ri], MAPS[mi], REDS[ri],
                        c->gen.med, c->xfer.med, c->comp.med, c->e2e.med,
                        c->comp.p95, c->e2e.p95);
                }
            }
            fprintf(out, "\n        }%s\n", (ci + 1 < NC) ? "," : "");
        }
        fprintf(out, "      }%s\n", (ki + 1 < NK) ? "," : "");
    }
    fprintf(out, "    }");
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s study-stage1.csv study-stage3.csv out.js\n", argv[0]);
        return 2;
    }
    ingest(argv[1], s1);
    ingest(argv[2], s3);

    FILE *out = fopen(argv[3], "w");
    if (!out) { fprintf(stderr, "cannot open %s: %s\n", argv[3], strerror(errno)); return 1; }

    fprintf(out, "// Auto-generated by ui/gen_study_data.c from new_results/*.csv. Do not edit manually.\n");
    fprintf(out, "window.QS_STUDY_DATA = {\n");
    fprintf(out, "  ks: [2, 3, 4],\n");
    fprintf(out, "  key_counts: [1, 16, 64, 256, 1024, 4096],\n");
    fprintf(out, "  meta: {\n");
    fprintf(out, "    cpu_model: \"%s\", logical_cores: %d, gpu_model: \"%s\", compute_capability: \"%s\",\n",
            g_cpu, g_cores, g_gpu, g_cc);
    fprintf(out, "    cuda_runtime: %d, cuda_driver: %d, revision: \"%s\", build_type: \"%s\", compiler: \"%s\",\n",
            g_rt, g_drv, g_rev, g_bt, g_comp);
    fprintf(out, "    warmups: %d, repeats: %d\n", g_warm, g_rep);
    fprintf(out, "  },\n");
    fprintf(out, "  workloads: {\n");
    emit_workload(out, "matvec_std", s1);
    fprintf(out, ",\n");
    emit_workload(out, "ntt_domain_gen", s3);
    fprintf(out, "\n  }\n};\n");
    fclose(out);
    return 0;
}
