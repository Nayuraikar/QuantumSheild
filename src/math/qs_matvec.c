#include "qs_matvec.h"

#include "qs_math.h"
#include "qs_ntt.h"
#include "qs_params.h"

#include <limits.h>
#include <stdint.h>

#ifdef QS_HAVE_OPENMP
#include <omp.h>
#endif

static uint64_t next_random(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(2685821657736338717);
}

int qs_matvec_generate(qs_matvec_key_t *keys, size_t key_count, int k,
                       uint64_t seed)
{
    if ((keys == NULL && key_count != 0U) || k < 2 || k > QS_MATVEC_MAX_K) {
        return -1;
    }
    for (size_t key = 0; key < key_count; ++key) {
        uint64_t state = seed ^ (UINT64_C(0x9e3779b97f4a7c15) * (key + 1U));
        if (state == 0U) state = UINT64_C(0x2545f4914f6cdd1d);
        keys[key].k = k;
        for (int row = 0; row < k; ++row) {
            for (int col = 0; col < k; ++col) {
                for (int coefficient = 0; coefficient < QS_POLY_DEGREE; ++coefficient) {
                    keys[key].matrix[row][col].coefficients[coefficient] =
                        (qs_coeff_t)(next_random(&state) % QS_MODULUS);
                }
            }
            for (int coefficient = 0; coefficient < QS_POLY_DEGREE; ++coefficient) {
                keys[key].secret[row].coefficients[coefficient] =
                    (qs_coeff_t)(next_random(&state) % QS_MODULUS);
                keys[key].error[row].coefficients[coefficient] =
                    (qs_coeff_t)(next_random(&state) % QS_MODULUS);
            }
        }
    }
    return 0;
}

static int valid_inputs(const qs_matvec_key_t *keys, size_t key_count,
                        qs_matvec_result_t *results)
{
    if ((keys == NULL || results == NULL) && key_count != 0U) return 0;
    for (size_t key = 0; key < key_count; ++key) {
        if (keys[key].k < 2 || keys[key].k > QS_MATVEC_MAX_K) return 0;
    }
    return 1;
}

static int one_ntt(const qs_matvec_key_t *key, qs_matvec_result_t *result)
{
    for (int row = 0; row < key->k; ++row) {
        result->value[row] = key->error[row];
        for (int col = 0; col < key->k; ++col) {
            qs_poly_t product;
            if (qs_poly_mul(&key->matrix[row][col], &key->secret[col], &product) != 0 ||
                qs_poly_add(&result->value[row], &product, &result->value[row]) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static int32_t canonical(int64_t value)
{
    return qs_mod_reduce(value);
}

static void schoolbook_product(const qs_poly_t *a, const qs_poly_t *b,
                               qs_poly_t *out)
{
    int64_t accum[QS_POLY_DEGREE] = {0};
    for (int i = 0; i < QS_POLY_DEGREE; ++i) {
        const int64_t ai = canonical(a->coefficients[i]);
        for (int j = 0; j < QS_POLY_DEGREE; ++j) {
            const int degree = i + j;
            const int64_t product = ai * canonical(b->coefficients[j]);
            accum[degree < QS_POLY_DEGREE ? degree : degree - QS_POLY_DEGREE] +=
                degree < QS_POLY_DEGREE ? product : -product;
        }
    }
    for (int i = 0; i < QS_POLY_DEGREE; ++i)
        out->coefficients[i] = (qs_coeff_t)canonical(accum[i]);
}

static int one_schoolbook(const qs_matvec_key_t *key, qs_matvec_result_t *result)
{
    for (int row = 0; row < key->k; ++row) {
        result->value[row] = key->error[row];
        for (int col = 0; col < key->k; ++col) {
            qs_poly_t product;
            schoolbook_product(&key->matrix[row][col], &key->secret[col], &product);
            if (qs_poly_add(&result->value[row], &product, &result->value[row]) != 0)
                return -1;
        }
    }
    return 0;
}

int qs_matvec_ntt(const qs_matvec_key_t *keys, size_t key_count,
                  qs_matvec_result_t *results)
{
    if (!valid_inputs(keys, key_count, results)) return -1;
    for (size_t key = 0; key < key_count; ++key)
        if (one_ntt(&keys[key], &results[key]) != 0) return -1;
    return 0;
}

int qs_matvec_schoolbook(const qs_matvec_key_t *keys, size_t key_count,
                         qs_matvec_result_t *results)
{
    if (!valid_inputs(keys, key_count, results)) return -1;
    for (size_t key = 0; key < key_count; ++key)
        if (one_schoolbook(&keys[key], &results[key]) != 0) return -1;
    return 0;
}

#ifdef QS_HAVE_OPENMP
int qs_matvec_ntt_openmp(const qs_matvec_key_t *keys, size_t key_count,
                         qs_matvec_result_t *results, int thread_count)
{
    if (!valid_inputs(keys, key_count, results) || thread_count < 1) return -1;
    if (key_count > (size_t)LLONG_MAX) return -1;
    int failed = 0;
#pragma omp parallel for num_threads(thread_count) reduction(|:failed) schedule(static)
    for (long long key = 0; key < (long long)key_count; ++key) {
        if (one_ntt(&keys[(size_t)key], &results[(size_t)key]) != 0) failed = 1;
    }
    return failed ? -1 : 0;
}
#endif
