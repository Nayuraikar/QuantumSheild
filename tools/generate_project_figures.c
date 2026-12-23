#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { NK = 3, NC = 6, NM_FINAL = 8, NM_STUDY = 4, NR = 3, NM_EK = 4, NT = 4, NMET_EK = 5 };
static const int KS[NK] = {2, 3, 4};
static const int COUNTS[NC] = {1, 16, 64, 256, 1024, 4096};
static const char *FINAL_NAMES[NM_FINAL] = {
    "Serial", "OpenMP best", "CUDA", "MPI 1r",
    "MPI+CUDA 1r", "MPI 2r", "MPI+CUDA 2r", "OpenACC"
};
static const char *STUDY_MAPS[NM_STUDY] = {"baseline", "per_key", "per_poly", "per_butterfly_smem"};
static const char *REDS[NR] = {"mod_q", "barrett", "montgomery"};
static const char *EK_METHODS[NM_EK] = {"serial_ek", "openmp_ek", "cuda_ek", "cuda_ek_omp"};
static const int THREADS[NT] = {1, 2, 4, 8};
static const char *EK_METRICS[NMET_EK] = {"hash_sample", "matvec", "transfer", "encoding", "end_to_end"};

static double f_e2e[NK][NC][NM_FINAL];
static double cuda_bd[NK][4];    /* packing, transfer, compute, unpacking at 4096 */
static double acc_bd[NK][2];     /* transfer, compute at 4096 */
static double s1_comp[NK][NM_STUDY][NR];
static double s3_comp[NK][NM_STUDY][NR];
static double ek_med[NK][NC][NM_EK][NT][NMET_EK];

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

static void ingest_final(const char *path, int which)
{
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0; (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        char *a[20]; int n = parse_csv(line, a, 20);
        if (n < 11 || strcmp(a[10], "ok") != 0) continue;
        int ki = k_idx(atoi(a[2])), ci = c_idx(atoi(a[3])), rank = atoi(a[4]);
        if (ki < 0 || ci < 0) continue;
        double med = strtod(a[8], NULL) * 1000.0;
        int mi = -1;
        if (which == 0) {
            if (!strcmp(a[0], "cuda_ntt") && atoi(a[3]) == 4096) {
                if (!strcmp(a[1], "packing")) cuda_bd[ki][0] = med;
                else if (!strcmp(a[1], "transfer")) cuda_bd[ki][1] = med;
                else if (!strcmp(a[1], "compute")) cuda_bd[ki][2] = med;
                else if (!strcmp(a[1], "unpacking")) cuda_bd[ki][3] = med;
            }
            if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "serial_ntt")) mi = 0;
            else if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "openmp_ntt")) {
                mi = 1;
                if (f_e2e[ki][ci][mi] == 0.0 || med < f_e2e[ki][ci][mi]) f_e2e[ki][ci][mi] = med;
                continue;
            }
            else if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "cuda_ntt")) mi = 2;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_ntt") && rank == 1) mi = 3;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_cuda_ntt") && rank == 1) mi = 4;
        } else if (which == 1) {
            /* Do not plot OpenMP rows from 2-rank file. */
            if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_ntt") && rank == 2) mi = 5;
            else if (!strcmp(a[1], "total") && !strcmp(a[0], "mpi_cuda_ntt") && rank == 2) mi = 6;
        } else if (which == 2) {
            if (!strcmp(a[0], "openacc_ntt") && atoi(a[3]) == 4096) {
                if (!strcmp(a[1], "transfer")) acc_bd[ki][0] = med;
                else if (!strcmp(a[1], "compute")) acc_bd[ki][1] = med;
            }
            if (!strcmp(a[1], "end_to_end") && !strcmp(a[0], "openacc_ntt")) mi = 7;
        }
        if (mi >= 0 && f_e2e[ki][ci][mi] == 0.0) f_e2e[ki][ci][mi] = med;
    }
    free(line); fclose(f);
}

static void ingest_study(const char *path, double out[NK][NM_STUDY][NR])
{
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0; (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        char *a[24]; int n = parse_csv(line, a, 24);
        if (n < 21 || strcmp(a[6], "ok") != 0 || strcmp(a[5], "compute") != 0) continue;
        if (atoi(a[4]) != 4096) continue;
        int ki = k_idx(atoi(a[3])), mi = m_idx(a[1]), ri = r_idx(a[2]);
        if (ki >= 0 && mi >= 0 && ri >= 0) out[ki][mi][ri] = strtod(a[7], NULL);
    }
    free(line); fclose(f);
}

static void ingest_ek(const char *path)
{
    FILE *f = fopen(path, "r"); if (!f) { perror(path); exit(1); }
    char *line = NULL; size_t cap = 0; (void)getline(&line, &cap, f);
    while (getline(&line, &cap, f) > 0) {
        char *a[20]; int n = parse_csv(line, a, 20);
        if (n < 17 || strcmp(a[10], "ok") != 0) continue;
        int mi = ek_m_idx(a[0]), ki = k_idx(atoi(a[1])), ci = c_idx(atoi(a[2]));
        int ti = t_idx(atoi(a[3])), meti = ek_met_idx(a[4]);
        if (mi >= 0 && ki >= 0 && ci >= 0 && ti >= 0 && meti >= 0) {
            ek_med[ki][ci][mi][ti][meti] = strtod(a[8], NULL);
        }
    }
    free(line); fclose(f);
}

static FILE *open_svg(const char *path, int w, int h, const char *title, const char *sub)
{
    FILE *f = fopen(path, "w"); if (!f) { perror(path); exit(1); }
    fprintf(f, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\">\n", w, h, w, h);
    fprintf(f, "<rect width=\"100%%\" height=\"100%%\" fill=\"#ffffff\"/>\n");
    fprintf(f, "<text x=\"%d\" y=\"24\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"16\" font-weight=\"bold\" fill=\"#141c2b\">%s</text>\n", w / 2, title);
    fprintf(f, "<text x=\"%d\" y=\"42\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#52627a\">%s</text>\n", w / 2, sub);
    return f;
}

static void draw_matvec_time_svg(int ki, const char *path)
{
    char title[128];
    snprintf(title, sizeof(title), "t = A*s + e: Median Time vs Key Count (k = %d)", KS[ki]);
    FILE *f = open_svg(path, 920, 540, title, "Source: final_results/matvec-all-ranks1.csv, ranks2.csv, openacc.csv (rev da00628)");
    const double left = 88, top = 58, w = 790, h = 370;
    double lo = 1e99, hi = 0;
    for (int j = 0; j < NC; ++j) for (int m = 0; m < NM_FINAL; ++m) {
        double v = f_e2e[ki][j][m];
        if (v > 0) { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    double ymin = pow(10.0, floor(log10(lo))), ymax = pow(10.0, ceil(log10(hi)));
    if (ymin == ymax) ymax *= 10.0;
    for (int e = (int)log10(ymin); e <= (int)log10(ymax); ++e) {
        double y = top + h - (e - log10(ymin)) / (log10(ymax) - log10(ymin)) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">10^%d</text>\n",
                left, y, left + w, left - 8, y + 4, e);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text x=\"%.1f\" y=\"468\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Key count (log scale)</text>\n", left + w / 2);
    fprintf(f, "<text transform=\"translate(22 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Median time (ms, log scale)</text>\n", top + h / 2);
    const char *colors[NM_FINAL] = {"#111827", "#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#d97706", "#0891b2", "#9d174d"};
    for (int m = 0; m < NM_FINAL; ++m) {
        fprintf(f, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"2\" points=\"", colors[m]);
        for (int j = 0; j < NC; ++j) {
            double x = left + log10((double)COUNTS[j]) / log10(4096.0) * w;
            double y = top + h - (log10(f_e2e[ki][j][m]) - log10(ymin)) / (log10(ymax) - log10(ymin)) * h;
            fprintf(f, "%.1f,%.1f ", x, y);
        }
        fprintf(f, "\"/>\n");
        for (int j = 0; j < NC; ++j) {
            double x = left + log10((double)COUNTS[j]) / log10(4096.0) * w;
            double y = top + h - (log10(f_e2e[ki][j][m]) - log10(ymin)) / (log10(ymax) - log10(ymin)) * h;
            fprintf(f, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"3.2\" fill=\"%s\"/>\n", x, y, colors[m]);
        }
    }
    for (int j = 0; j < NC; ++j) {
        double x = left + log10((double)COUNTS[j]) / log10(4096.0) * w;
        fprintf(f, "<text x=\"%.1f\" y=\"446\" text-anchor=\"middle\" font-size=\"11\" font-family=\"monospace\" fill=\"#141c2b\">%d</text>\n", x, COUNTS[j]);
    }
    for (int m = 0; m < NM_FINAL; ++m) {
        int x = 90 + (m % 4) * 200, y = 496 + (m / 4) * 20;
        fprintf(f, "<line x1=\"%d\" y1=\"%d\" x2=\"%d\" y2=\"%d\" stroke=\"%s\" stroke-width=\"3\"/><text x=\"%d\" y=\"%d\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">%s</text>\n",
                x, y - 4, x + 18, y - 4, colors[m], x + 24, y, FINAL_NAMES[m]);
    }
    fputs("</svg>\n", f); fclose(f);
}

static void draw_matvec_speedup_svg(const char *path)
{
    FILE *f = open_svg(path, 920, 520, "t = A*s + e: Speedup vs Serial at 4096 Keys", "Source: final_results/matvec-all-ranks1.csv, ranks2.csv, openacc.csv (rev da00628)");
    const double left = 80, top = 60, w = 800, h = 340, ymax = 130.0;
    for (int v = 0; v <= 120; v += 30) {
        double y = top + h - (v / ymax) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">%dx</text>\n",
                left, y, left + w, left - 8, y + 4, v);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text transform=\"translate(22 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Speedup vs Serial (x)</text>\n", top + h / 2);
    const char *colors[7] = {"#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#d97706", "#0891b2", "#9d174d"};
    for (int ki = 0; ki < NK; ++ki) {
        double cx = left + (ki + 0.5) * (w / 3.0);
        fprintf(f, "<text x=\"%.1f\" y=\"424\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\" fill=\"#141c2b\">k = %d</text>\n", cx, KS[ki]);
        for (int m = 1; m < NM_FINAL; ++m) {
            double sp = f_e2e[ki][5][0] / f_e2e[ki][5][m];
            double bh = (sp / ymax) * h;
            double x = cx - 98 + (m - 1) * 28;
            fprintf(f, "<rect x=\"%.1f\" y=\"%.1f\" width=\"22\" height=\"%.1f\" fill=\"%s\"/>\n", x, top + h - bh, bh, colors[m - 1]);
            if (sp >= 20.0) {
                fprintf(f, "<text x=\"%.1f\" y=\"%.1f\" text-anchor=\"middle\" font-size=\"9\" font-family=\"monospace\" fill=\"#141c2b\">%.0f</text>\n", x + 11, top + h - bh - 4, sp);
            }
        }
    }
    for (int m = 1; m < NM_FINAL; ++m) {
        int x = 85 + ((m - 1) % 4) * 200, y = 462 + ((m - 1) / 4) * 20;
        fprintf(f, "<rect x=\"%d\" y=\"%d\" width=\"12\" height=\"12\" fill=\"%s\"/><text x=\"%d\" y=\"%d\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">%s</text>\n",
                x, y - 10, colors[m - 1], x + 18, y, FINAL_NAMES[m]);
    }
    fputs("</svg>\n", f); fclose(f);
}

static void draw_cuda_vs_openacc_svg(const char *path)
{
    FILE *f = open_svg(path, 920, 500, "CUDA vs OpenACC Stage Breakdown at 4096 Keys (Non-Overlapping Stages)", "Source: final_results/matvec-all-ranks1.csv and matvec-openacc.csv (rev da00628)");
    const double left = 80, top = 60, w = 800, h = 320, ymax = 90.0;
    for (int v = 0; v <= 90; v += 15) {
        double y = top + h - (v / ymax) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">%d ms</text>\n",
                left, y, left + w, left - 8, y + 4, v);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text transform=\"translate(22 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Median time (ms)</text>\n", top + h / 2);
    const char *scols[4] = {"#0284c7", "#0f766e", "#1c2536", "#94a3b8"};
    const char *snames[4] = {"Packing (host)", "Transfer (H2D+D2H)", "Compute (GPU)", "Unpacking (host)"};
    for (int ki = 0; ki < NK; ++ki) {
        double cx = left + (ki + 0.5) * (w / 3.0);
        fprintf(f, "<text x=\"%.1f\" y=\"422\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\" fill=\"#141c2b\">k = %d</text>\n", cx, KS[ki]);
        /* CUDA bar */
        double ycur = top + h;
        for (int s = 0; s < 4; ++s) {
            double bh = (cuda_bd[ki][s] / ymax) * h;
            ycur -= bh;
            fprintf(f, "<rect x=\"%.1f\" y=\"%.1f\" width=\"54\" height=\"%.1f\" fill=\"%s\"/>\n", cx - 64, ycur, bh, scols[s]);
        }
        fprintf(f, "<text x=\"%.1f\" y=\"400\" text-anchor=\"middle\" font-size=\"10\" font-family=\"sans-serif\" fill=\"#141c2b\">CUDA</text>\n", cx - 37);
        /* OpenACC bar (transfer + compute) */
        ycur = top + h;
        for (int s = 0; s < 2; ++s) {
            double bh = (acc_bd[ki][s] / ymax) * h;
            ycur -= bh;
            fprintf(f, "<rect x=\"%.1f\" y=\"%.1f\" width=\"54\" height=\"%.1f\" fill=\"%s\"/>\n", cx + 10, ycur, bh, scols[s + 1]);
        }
        fprintf(f, "<text x=\"%.1f\" y=\"400\" text-anchor=\"middle\" font-size=\"10\" font-family=\"sans-serif\" fill=\"#141c2b\">OpenACC</text>\n", cx + 37);
    }
    for (int s = 0; s < 4; ++s) {
        int x = 110 + s * 195;
        fprintf(f, "<rect x=\"%d\" y=\"452\" width=\"12\" height=\"12\" fill=\"%s\"/><text x=\"%d\" y=\"462\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">%s</text>\n",
                x, scols[s], x + 18, snames[s]);
    }
    fputs("</svg>\n", f); fclose(f);
}

static void draw_study_svg(const double grid[NK][NM_STUDY][NR], const char *title, const char *sub, const char *path)
{
    FILE *f = open_svg(path, 960, 520, title, sub);
    const double left = 88, top = 60, w = 830, h = 340;
    double hi = 0;
    for (int ki = 0; ki < NK; ++ki) for (int m = 0; m < NM_STUDY; ++m) for (int r = 0; r < NR; ++r)
        if (grid[ki][m][r] > hi) hi = grid[ki][m][r];
    double ymax = ceil(hi * 1.15);
    if (ymax < 1.0) ymax = 1.0;
    for (int i = 0; i <= 4; ++i) {
        double v = ymax * i / 4.0, y = top + h - (v / ymax) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">%.1f ms</text>\n",
                left, y, left + w, left - 8, y + 4, v);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text transform=\"translate(20 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">GPU compute median (ms)</text>\n", top + h / 2);
    const char *rcols[3] = {"#1c2536", "#2563eb", "#0f766e"};
    for (int ki = 0; ki < NK; ++ki) {
        double gx = left + ki * (w / 3.0);
        fprintf(f, "<text x=\"%.1f\" y=\"432\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\" fill=\"#141c2b\">k = %d</text>\n", gx + w / 6.0, KS[ki]);
        for (int m = 0; m < NM_STUDY; ++m) {
            double mx = gx + 20 + m * 62;
            const char *mlbl = (m == 0) ? "base" : (m == 1) ? "key" : (m == 2) ? "poly" : "smem";
            fprintf(f, "<text x=\"%.1f\" y=\"415\" text-anchor=\"middle\" font-size=\"10\" font-family=\"monospace\" fill=\"#52627a\">%s</text>\n", mx + 24, mlbl);
            for (int r = 0; r < NR; ++r) {
                double v = grid[ki][m][r];
                if (v <= 0) continue;
                double bh = (v / ymax) * h;
                fprintf(f, "<rect x=\"%.1f\" y=\"%.1f\" width=\"14\" height=\"%.1f\" fill=\"%s\"/>\n", mx + r * 16, top + h - bh, bh, rcols[r]);
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        int x = 260 + r * 160;
        fprintf(f, "<rect x=\"%d\" y=\"464\" width=\"12\" height=\"12\" fill=\"%s\"/><text x=\"%d\" y=\"474\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">%s</text>\n",
                x, rcols[r], x + 18, REDS[r]);
    }
    fputs("</svg>\n", f); fclose(f);
}

static void draw_ek_time_svg(int ki, const char *path)
{
    char title[128];
    snprintf(title, sizeof(title), "ML-KEM ek: End-to-End Median Time vs Key Count (k = %d)", KS[ki]);
    FILE *f = open_svg(path, 920, 520, title, "Source: new_results/mlkem-ek.csv (rev 5dd8006, synthetic inputs, best thread count per method)");
    const double left = 88, top = 58, w = 790, h = 360;
    double vals[NC][NM_EK];
    double lo = 1e99, hi = 0;
    for (int ci = 0; ci < NC; ++ci) for (int mi = 0; mi < NM_EK; ++mi) {
        double best = 1e99;
        for (int ti = 0; ti < NT; ++ti) {
            double v = ek_med[ki][ci][mi][ti][4];
            if (v > 0 && v < best) best = v;
        }
        vals[ci][mi] = (best < 1e90) ? best : 0.0;
        if (vals[ci][mi] > 0) { if (vals[ci][mi] < lo) lo = vals[ci][mi]; if (vals[ci][mi] > hi) hi = vals[ci][mi]; }
    }
    double ymin = pow(10.0, floor(log10(lo))), ymax = pow(10.0, ceil(log10(hi)));
    if (ymin == ymax) ymax *= 10.0;
    for (int e = (int)log10(ymin); e <= (int)log10(ymax); ++e) {
        double y = top + h - (e - log10(ymin)) / (log10(ymax) - log10(ymin)) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">10^%d</text>\n",
                left, y, left + w, left - 8, y + 4, e);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text x=\"%.1f\" y=\"456\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Key count (log scale)</text>\n", left + w / 2);
    fprintf(f, "<text transform=\"translate(22 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Median end-to-end time (ms, log scale)</text>\n", top + h / 2);
    const char *cols[4] = {"#1c2536", "#2563eb", "#0f766e", "#d97706"};
    for (int mi = 0; mi < NM_EK; ++mi) {
        fprintf(f, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"2.4\" points=\"", cols[mi]);
        for (int ci = 0; ci < NC; ++ci) {
            double x = left + log10((double)COUNTS[ci]) / log10(4096.0) * w;
            double y = top + h - (log10(vals[ci][mi]) - log10(ymin)) / (log10(ymax) - log10(ymin)) * h;
            fprintf(f, "%.1f,%.1f ", x, y);
        }
        fprintf(f, "\"/>\n");
        for (int ci = 0; ci < NC; ++ci) {
            double x = left + log10((double)COUNTS[ci]) / log10(4096.0) * w;
            double y = top + h - (log10(vals[ci][mi]) - log10(ymin)) / (log10(ymax) - log10(ymin)) * h;
            fprintf(f, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"3.5\" fill=\"%s\"/>\n", x, y, cols[mi]);
        }
    }
    for (int ci = 0; ci < NC; ++ci) {
        double x = left + log10((double)COUNTS[ci]) / log10(4096.0) * w;
        fprintf(f, "<text x=\"%.1f\" y=\"436\" text-anchor=\"middle\" font-size=\"11\" font-family=\"monospace\" fill=\"#141c2b\">%d</text>\n", x, COUNTS[ci]);
    }
    for (int mi = 0; mi < NM_EK; ++mi) {
        int x = 140 + mi * 185;
        fprintf(f, "<line x1=\"%d\" y1=\"488\" x2=\"%d\" y2=\"488\" stroke=\"%s\" stroke-width=\"3\"/><text x=\"%d\" y=\"492\" font-size=\"12\" font-family=\"sans-serif\" fill=\"#141c2b\">%s</text>\n",
                x, x + 20, cols[mi], x + 26, EK_METHODS[mi]);
    }
    fputs("</svg>\n", f); fclose(f);
}

static void draw_ek_breakdown_svg(const char *path)
{
    FILE *f = open_svg(path, 960, 520, "ML-KEM ek: Non-Overlapping Stage Breakdown at 4096 Keys", "Source: new_results/mlkem-ek.csv (rev 5dd8006, best thread count per method)");
    const double left = 88, top = 60, w = 830, h = 340, ymax = 2300.0;
    for (int v = 0; v <= 2000; v += 500) {
        double y = top + h - (v / ymax) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">%d ms</text>\n",
                left, y, left + w, left - 8, y + 4, v);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text transform=\"translate(22 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Median time (ms)</text>\n", top + h / 2);
    const char *scols[4] = {"#2563eb", "#1c2536", "#0f766e", "#d97706"};
    const char *snames[4] = {"hash_sample", "matvec", "transfer", "encoding"};
    const char *mlbls[4] = {"serial", "omp", "cuda", "cu+omp"};
    for (int ki = 0; ki < NK; ++ki) {
        double gx = left + ki * (w / 3.0);
        fprintf(f, "<text x=\"%.1f\" y=\"432\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\" fill=\"#141c2b\">k = %d</text>\n", gx + w / 6.0, KS[ki]);
        for (int mi = 0; mi < NM_EK; ++mi) {
            int best_ti = 0; double best_e2e = 1e99;
            for (int ti = 0; ti < NT; ++ti) {
                double v = ek_med[ki][5][mi][ti][4];
                if (v > 0 && v < best_e2e) { best_e2e = v; best_ti = ti; }
            }
            double bx = gx + 36 + mi * 56;
            double ycur = top + h;
            for (int s = 0; s < 4; ++s) {
                double bh = (ek_med[ki][5][mi][best_ti][s] / ymax) * h;
                ycur -= bh;
                fprintf(f, "<rect x=\"%.1f\" y=\"%.1f\" width=\"38\" height=\"%.1f\" fill=\"%s\"/>\n", bx, ycur, bh, scols[s]);
            }
            fprintf(f, "<text x=\"%.1f\" y=\"414\" text-anchor=\"middle\" font-size=\"10\" font-family=\"monospace\" fill=\"#52627a\">%s</text>\n", bx + 19, mlbls[mi]);
        }
    }
    for (int s = 0; s < 4; ++s) {
        int x = 180 + s * 165;
        fprintf(f, "<rect x=\"%d\" y=\"464\" width=\"12\" height=\"12\" fill=\"%s\"/><text x=\"%d\" y=\"474\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">%s</text>\n",
                x, scols[s], x + 18, snames[s]);
    }
    fputs("</svg>\n", f); fclose(f);
}

static void draw_ek_threads_svg(const char *path)
{
    FILE *f = open_svg(path, 920, 520, "ML-KEM ek: Effect of Thread Count at 4096 Keys", "Source: new_results/mlkem-ek.csv (rev 5dd8006, openmp_ek vs cuda_ek_omp)");
    const double left = 88, top = 60, w = 790, h = 350, ymax = 2300.0;
    for (int v = 0; v <= 2000; v += 500) {
        double y = top + h - (v / ymax) * h;
        fprintf(f, "<path d=\"M %.1f %.1f H %.1f\" stroke=\"#e2e8f0\"/><text x=\"%.1f\" y=\"%.1f\" text-anchor=\"end\" font-size=\"11\" font-family=\"monospace\" fill=\"#52627a\">%d ms</text>\n",
                left, y, left + w, left - 8, y + 4, v);
    }
    fprintf(f, "<path d=\"M %.1f %.1f V %.1f H %.1f\" fill=\"none\" stroke=\"#141c2b\"/>\n", left, top, top + h, left + w);
    fprintf(f, "<text x=\"%.1f\" y=\"452\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">OpenMP thread count</text>\n", left + w / 2);
    fprintf(f, "<text transform=\"translate(22 %.1f) rotate(-90)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#141c2b\">Median end-to-end time (ms)</text>\n", top + h / 2);
    const char *omp_cols[3] = {"#93c5fd", "#3b82f6", "#1d4ed8"};
    const char *cu_cols[3] = {"#5eead4", "#0d9488", "#115e59"};
    for (int ki = 0; ki < NK; ++ki) {
        fprintf(f, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"2.2\" points=\"", omp_cols[ki]);
        for (int ti = 0; ti < NT; ++ti) {
            double x = left + (ti / 3.0) * w;
            double y = top + h - (ek_med[ki][5][1][ti][4] / ymax) * h;
            fprintf(f, "%.1f,%.1f ", x, y);
        }
        fprintf(f, "\"/>\n");
        fprintf(f, "<polyline fill=\"none\" stroke=\"%s\" stroke-width=\"2.4\" stroke-dasharray=\"6 3\" points=\"", cu_cols[ki]);
        for (int ti = 0; ti < NT; ++ti) {
            double x = left + (ti / 3.0) * w;
            double y = top + h - (ek_med[ki][5][3][ti][4] / ymax) * h;
            fprintf(f, "%.1f,%.1f ", x, y);
        }
        fprintf(f, "\"/>\n");
    }
    for (int ti = 0; ti < NT; ++ti) {
        double x = left + (ti / 3.0) * w;
        fprintf(f, "<text x=\"%.1f\" y=\"430\" text-anchor=\"middle\" font-size=\"11\" font-family=\"monospace\" fill=\"#141c2b\">%d</text>\n", x, THREADS[ti]);
    }
    for (int ki = 0; ki < NK; ++ki) {
        int x1 = 90 + ki * 260;
        fprintf(f, "<line x1=\"%d\" y1=\"484\" x2=\"%d\" y2=\"484\" stroke=\"%s\" stroke-width=\"3\"/><text x=\"%d\" y=\"488\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">openmp_ek k=%d</text>\n",
                x1, x1 + 18, omp_cols[ki], x1 + 24, KS[ki]);
        fprintf(f, "<line x1=\"%d\" y1=\"504\" x2=\"%d\" y2=\"504\" stroke=\"%s\" stroke-width=\"3\" stroke-dasharray=\"6 3\"/><text x=\"%d\" y=\"508\" font-size=\"11\" font-family=\"sans-serif\" fill=\"#141c2b\">cuda_ek_omp k=%d</text>\n",
                x1, x1 + 18, cu_cols[ki], x1 + 24, KS[ki]);
    }
    fputs("</svg>\n", f); fclose(f);
}

int main(void)
{
    mkdir("report_assets", 0755);
    ingest_final("final_results/matvec-all-ranks1.csv", 0);
    ingest_final("final_results/matvec-all-ranks2.csv", 1);
    ingest_final("final_results/matvec-openacc.csv", 2);
    ingest_study("new_results/study-stage1.csv", s1_comp);
    ingest_study("new_results/study-stage3.csv", s3_comp);
    ingest_ek("new_results/mlkem-ek.csv");

    draw_matvec_time_svg(0, "report_assets/fig1_matvec_time_k2.svg");
    draw_matvec_time_svg(1, "report_assets/fig2_matvec_time_k3.svg");
    draw_matvec_time_svg(2, "report_assets/fig3_matvec_time_k4.svg");
    draw_matvec_speedup_svg("report_assets/fig4_matvec_speedup_4096.svg");
    draw_cuda_vs_openacc_svg("report_assets/fig5_cuda_vs_openacc_4096.svg");
    draw_study_svg(s1_comp, "Optimisation Study (matvec_std): GPU Compute at 4096 Keys",
                   "Source: new_results/study-stage1.csv (rev e5e8862)", "report_assets/fig6_study_matvec_std_4096.svg");
    draw_study_svg(s3_comp, "Optimisation Study (ntt_domain_gen): GPU Compute at 4096 Keys",
                   "Source: new_results/study-stage3.csv (rev e5e8862)", "report_assets/fig7_study_ntt_domain_4096.svg");
    draw_ek_time_svg(0, "report_assets/fig8_ek_time_k2.svg");
    draw_ek_time_svg(1, "report_assets/fig9_ek_time_k3.svg");
    draw_ek_time_svg(2, "report_assets/fig10_ek_time_k4.svg");
    draw_ek_breakdown_svg("report_assets/fig11_ek_breakdown_4096.svg");
    draw_ek_threads_svg("report_assets/fig12_ek_threads_4096.svg");
    printf("Generated 12 SVG figures in report_assets/\n");
    return 0;
}
