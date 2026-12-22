#include "qs_matvec.h"
#include "qs_params.h"
#ifdef _OPENACC
#include <openacc.h>
#else
/* Allows this translation unit to be compiled as plain C for host arithmetic checks. */
#define acc_device_not_host 0
#define acc_on_device(device) 0
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <time.h>

static double seconds(void)
{
    struct timespec t;
    (void)clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static int32_t host_red(int64_t x)
{
    x %= QS_MODULUS;
    if (x < 0) x += QS_MODULUS;
    return (int32_t)x;
}

static int32_t host_mul(int64_t a, int64_t b)
{
    return host_red((int64_t)host_red(a) * host_red(b));
}

static unsigned host_br7(unsigned x)
{
    unsigned r = 0U;
    for (unsigned i = 0U; i < 7U; ++i) { r = (r << 1U) | (x & 1U); x >>= 1U; }
    return r;
}

static int32_t host_power(int32_t a, unsigned e)
{
    int32_t r = 1;
    while (e != 0U) { if (e & 1U) r = host_mul(r, a); a = host_mul(a, a); e >>= 1U; }
    return r;
}

#pragma acc routine seq
static int32_t d_red(int64_t x)
{
    x %= QS_MODULUS;
    if (x < 0) x += QS_MODULUS;
    return (int32_t)x;
}

#pragma acc routine seq
static int32_t d_mul(int64_t a, int64_t b)
{
    return d_red((int64_t)d_red(a) * d_red(b));
}

#pragma acc routine seq
static void d_product_inverse(const qs_poly_t *a, const qs_poly_t *b,
                              const int32_t *twiddles, const int32_t *gammas,
                              qs_poly_t *out)
{
    int32_t x[QS_POLY_DEGREE], y[QS_POLY_DEGREE], product[QS_POLY_DEGREE];
    for (int i = 0; i < QS_POLY_DEGREE; ++i) {
        x[i] = d_red(a->coefficients[i]);
        y[i] = d_red(b->coefficients[i]);
    }

    unsigned ti = 1U;
    for (int length = QS_POLY_DEGREE / 2; length >= 2; length /= 2) {
        for (int start = 0; start < QS_POLY_DEGREE; start += 2 * length) {
            const int32_t zeta = twiddles[ti++];
            for (int offset = 0; offset < length; ++offset) {
                const int lower = start + offset, upper = lower + length;
                int32_t p = d_mul(zeta, x[upper]), v = x[lower];
                x[upper] = d_red(v - p); x[lower] = d_red(v + p);
                p = d_mul(zeta, y[upper]); v = y[lower];
                y[upper] = d_red(v - p); y[lower] = d_red(v + p);
            }
        }
    }
    for (int i = 0; i < QS_POLY_DEGREE / 2; ++i) {
        const int c = 2 * i;
        const int32_t a0=x[c], a1=x[c+1], b0=y[c], b1=y[c+1], gamma=gammas[i];
        product[c] = d_red(d_mul(a0,b0) + (int64_t)d_mul(d_mul(a1,b1),gamma));
        product[c+1] = d_red(d_mul(a0,b1) + (int64_t)d_mul(a1,b0));
    }

    unsigned inverse_index = 127U;
    for (int length = 2; length <= QS_POLY_DEGREE / 2; length *= 2) {
        for (int start = 0; start < QS_POLY_DEGREE; start += 2 * length) {
            const int32_t zeta = twiddles[inverse_index--];
            for (int offset = 0; offset < length; ++offset) {
                const int lower = start + offset, upper = lower + length;
                const int32_t lower_value = product[lower], upper_value = product[upper];
                product[lower] = d_red((int64_t)lower_value + upper_value);
                product[upper] = d_mul(zeta, (int64_t)upper_value - lower_value);
            }
        }
    }
    for (int i = 0; i < QS_POLY_DEGREE; ++i)
        out->coefficients[i] = (qs_coeff_t)d_mul(product[i], 3303);
}

/* Returns false when the OpenACC compute region ran on the host. */
int qs_matvec_openacc_available(void)
{
#ifdef _OPENACC
    int device = 0;
#pragma acc parallel copyout(device)
    { device = acc_on_device(acc_device_not_host); }
    return device;
#else
    return 1;
#endif
}

int qs_matvec_openacc(const qs_matvec_key_t *keys, size_t n, qs_matvec_result_t *out,
                      double *compute_ms, double *transfer_ms, double *total_ms)
{
    if ((!keys || !out) && n != 0U) return -1;
    int32_t twiddles[128], gammas[128];
    for (unsigned i = 0U; i < 128U; ++i) {
        twiddles[i] = host_power(17, host_br7(i));
        gammas[i] = host_power(17, 2U * host_br7(i) + 1U);
    }
    qs_poly_t *partials = (qs_poly_t *)calloc(n * QS_MATVEC_MAX_K * QS_MATVEC_MAX_K,
                                               sizeof(*partials));
    if (partials == NULL && n != 0U) return -1;

    const double total_start = seconds();
    qs_matvec_key_t *dk = (qs_matvec_key_t *)keys;
    qs_matvec_result_t *dr = out;
#pragma acc data create(dk[0:n], twiddles[0:128], gammas[0:128], partials[0:n*16], dr[0:n])
    {
        const double h2d_start = seconds();
#pragma acc update device(dk[0:n], twiddles[0:128], gammas[0:128])
        const double h2d = seconds() - h2d_start;
        const double compute_start = seconds();
#pragma acc parallel loop present(dk[0:n], partials[0:n*16], twiddles[0:128], gammas[0:128])
        for (size_t task = 0; task < n * 16U; ++task) {
                    const size_t key = task / 16U;
                    const int row = (int)((task % 16U) / 4U);
                    const int col = (int)(task % 4U);
                    if (row < dk[key].k && col < dk[key].k) {
                    const size_t index = task;
                    d_product_inverse(&dk[key].matrix[row][col], &dk[key].secret[col],
                                      twiddles, gammas, &partials[index]);
                }
        }
#pragma acc parallel loop present(dk[0:n], partials[0:n*16], dr[0:n])
        for (size_t task = 0; task < n * 4U * QS_POLY_DEGREE; ++task) {
                    const size_t key = task / (4U * QS_POLY_DEGREE);
                    const int row = (int)((task / QS_POLY_DEGREE) % 4U);
                    const int coefficient = (int)(task % QS_POLY_DEGREE);
                    if (row < dk[key].k) {
                    int64_t sum = d_red(dk[key].error[row].coefficients[coefficient]);
                    for (int col = 0; col < dk[key].k; ++col) {
                        const size_t index = key * 16U + (size_t)row * 4U + (size_t)col;
                        sum += partials[index].coefficients[coefficient];
                    }
                    dr[key].value[row].coefficients[coefficient] = (qs_coeff_t)d_red(sum);
                }
        }
        const double compute = seconds() - compute_start;
        const double d2h_start = seconds();
#pragma acc update self(dr[0:n])
        const double d2h = seconds() - d2h_start;
        if (compute_ms) *compute_ms = compute * 1000.0;
        if (transfer_ms) *transfer_ms = (h2d + seconds() - d2h_start) * 1000.0;
    }
    if (total_ms) *total_ms = (seconds() - total_start) * 1000.0;
    free(partials);
    return 0;
}
