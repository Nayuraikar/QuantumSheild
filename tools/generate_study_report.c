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
    double gen_ms;
    double xfer_ms;
    double comp_ms;
    double e2e_ms;
} cell_t;

static cell_t s1[NK][NC][NM][NR];
static cell_t s3[NK][NC][NM][NR];

static char g_gpu[128] = "unknown";
static char g_cc[32] = "unknown";
static char g_cpu[128] = "unknown";
static int g_cores = 0;
static char g_rev[32] = "unknown";
static char g_comp[64] = "unknown";
static int g_warmups = 0, g_repeats = 0;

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
    if (!f) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        exit(1);
    }
    char *line = NULL;
    size_t cap = 0;
    (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        char *a[24];
        int n = parse_csv(line, a, 24);
        if (n < 21 || strcmp(a[6], "ok") != 0) continue;
        if (g_warmups == 0) {
            g_warmups = atoi(a[9]);
            g_repeats = atoi(a[10]);
            snprintf(g_cpu, sizeof(g_cpu), "%s", a[11]);
            g_cores = atoi(a[12]);
            snprintf(g_gpu, sizeof(g_gpu), "%s", a[13]);
            snprintf(g_cc, sizeof(g_cc), "%s", a[14]);
            snprintf(g_rev, sizeof(g_rev), "%s", a[17]);
            snprintf(g_comp, sizeof(g_comp), "%s", a[20]);
        }
        int ki = k_idx(atoi(a[3]));
        int ci = c_idx(atoi(a[4]));
        int mi = m_idx(a[1]);
        int ri = r_idx(a[2]);
        if (ki < 0 || ci < 0 || mi < 0 || ri < 0) continue;
        double med = strtod(a[7], NULL);
        cell_t *c = &grid[ki][ci][mi][ri];
        c->present = 1;
        if (strcmp(a[5], "generation") == 0) c->gen_ms = med;
        else if (strcmp(a[5], "transfer") == 0) c->xfer_ms = med;
        else if (strcmp(a[5], "compute") == 0) c->comp_ms = med;
        else if (strcmp(a[5], "end_to_end") == 0) c->e2e_ms = med;
    }
    free(line);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "usage: %s study-stage1.csv study-stage3.csv out.md\n", argv[0]);
        return 2;
    }
    ingest(argv[1], s1);
    ingest(argv[2], s3);

    FILE *out = fopen(argv[3], "w");
    if (!out) { perror(argv[3]); return 1; }

    fprintf(out, "## Optimisation study (CUDA mappings, reductions, and GPU matrix generation)\n\n");
    fprintf(out, "Measured on %s (CC %s) with %s (%d logical cores), %s, revision `%s` (%d warm-ups, %d repeats; median ms).\n\n",
            g_gpu, g_cc, g_cpu, g_cores, g_comp, g_rev, g_warmups, g_repeats);

    fprintf(out, "### Important caveats\n\n");
    fprintf(out, "- `per_key` computes $k^2 + k$ forward NTTs per key (each secret polynomial once per column), whereas `per_poly`, `per_butterfly_smem`, and `baseline` compute $2k^2$ forward NTTs.\n");
    fprintf(out, "- In `matvec_std` at `k=4`, 4096 keys, `per_butterfly_smem` (`barrett`) has `generation + transfer + compute` = %.2f + %.2f + %.2f = %.2f ms vs `end_to_end` = %.2f ms (a %.2f ms gap). Host-side packing and unpacking in `qs_cuda_matvec_mapping` is the likely, unmeasured, cause of this gap.\n",
            s1[2][5][3][1].gen_ms, s1[2][5][3][1].xfer_ms, s1[2][5][3][1].comp_ms,
            s1[2][5][3][1].gen_ms + s1[2][5][3][1].xfer_ms + s1[2][5][3][1].comp_ms,
            s1[2][5][3][1].e2e_ms,
            s1[2][5][3][1].e2e_ms - (s1[2][5][3][1].gen_ms + s1[2][5][3][1].xfer_ms + s1[2][5][3][1].comp_ms));
    fprintf(out, "- Why `per_poly` compute slows down (`%.2f` ms at `k=3`, `%.2f` ms at `k=4`, 4096 keys, `mod_q`) compared to `per_key` (`%.2f` ms and `%.2f` ms) is inferred from its 512-byte-strided global-memory accesses and $2k^2$ forward NTTs, not profiled with hardware counters.\n",
            s1[1][5][2][0].comp_ms, s1[2][5][2][0].comp_ms,
            s1[1][5][1][0].comp_ms, s1[2][5][1][0].comp_ms);
    fprintf(out, "- Montgomery reduction is not faster in every case (for example, in `matvec_std` `per_butterfly_smem` at `k=2`, 4096 keys, `mod_q` compute is `%.3f` ms vs `montgomery` `%.3f` ms; in `per_poly` at `k=3`, 4096 keys, `barrett` compute is `%.3f` ms vs `montgomery` `%.3f` ms).\n",
            s1[0][5][3][0].comp_ms, s1[0][5][3][2].comp_ms,
            s1[1][5][2][1].comp_ms, s1[1][5][2][2].comp_ms);
    fprintf(out, "- Study `end_to_end` in `matvec_std` includes host input generation (`qs_matvec_generate`), so do not compare it with `final_results/`. The two study workloads (`matvec_std` and `ntt_domain_gen`) are not comparable either.\n\n");

    fprintf(out, "### Stage 1 & 2: `matvec_std` at 4096 keys (compute vs end-to-end, median ms)\n\n");
    fprintf(out, "| Mapping | Reduction | k=2 compute | k=2 end_to_end | k=3 compute | k=3 end_to_end | k=4 compute | k=4 end_to_end |\n");
    fprintf(out, "|---|---|---:|---:|---:|---:|---:|---:|\n");
    for (int m = 0; m < NM; ++m) {
        for (int r = 0; r < NR; ++r) {
            if (!s1[0][5][m][r].present) continue;
            fprintf(out, "| %s | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |\n",
                    MAPS[m], REDS[r],
                    s1[0][5][m][r].comp_ms, s1[0][5][m][r].e2e_ms,
                    s1[1][5][m][r].comp_ms, s1[1][5][m][r].e2e_ms,
                    s1[2][5][m][r].comp_ms, s1[2][5][m][r].e2e_ms);
        }
    }

    fprintf(out, "\n### Stage 3: `ntt_domain_gen` at 4096 keys (generation, compute, end-to-end, median ms)\n\n");
    fprintf(out, "| Mapping | Reduction | k=2 gen | k=2 compute | k=2 e2e | k=3 gen | k=3 compute | k=3 e2e | k=4 gen | k=4 compute | k=4 e2e |\n");
    fprintf(out, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (int m = 1; m < NM; ++m) {
        for (int r = 0; r < NR; ++r) {
            if (!s3[0][5][m][r].present) continue;
            fprintf(out, "| %s | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |\n",
                    MAPS[m], REDS[r],
                    s3[0][5][m][r].gen_ms, s3[0][5][m][r].comp_ms, s3[0][5][m][r].e2e_ms,
                    s3[1][5][m][r].gen_ms, s3[1][5][m][r].comp_ms, s3[1][5][m][r].e2e_ms,
                    s3[2][5][m][r].gen_ms, s3[2][5][m][r].comp_ms, s3[2][5][m][r].e2e_ms);
        }
    }

    fclose(out);
    return 0;
}
