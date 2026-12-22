#ifndef QS_CUDA_H
#define QS_CUDA_H

#include "qs_poly.h"
#include "qs_matvec.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QS_CUDA_MOD_REDUCE = 0,
    QS_CUDA_MOD_ADD = 1,
    QS_CUDA_MOD_SUB = 2,
    QS_CUDA_MOD_MUL = 3
} qs_cuda_mod_operation_t;

typedef enum { QS_AWACS_FORWARD_NTT=0, QS_AWACS_INVERSE_NTT=1,
               QS_AWACS_BASE_MULTIPLY=2, QS_AWACS_POLY_MULTIPLY=3 } qs_awacs_operation_t;
typedef enum { QS_AWACS_FIXED=0, QS_AWACS_RULE_BASED=1 } qs_awacs_policy_t;
typedef enum { QS_AWACS_LATENCY=0, QS_AWACS_THROUGHPUT=1 } qs_awacs_objective_t;
typedef enum { QS_AWACS_SINGLE=0, QS_AWACS_BATCH=1 } qs_awacs_variant_t;
typedef enum { QS_STRATEGY_FULL_BATCH=0, QS_STRATEGY_MULTI_POLY_BLOCK=1, QS_STRATEGY_CHUNKED=2 } qs_awacs_strategy_t;
typedef enum { QS_AWACS_LAUNCH_FIXED_128_256=0 } qs_awacs_launch_id_t;
typedef struct {
    qs_awacs_operation_t operation;
    size_t polynomial_count, batch_count, coefficient_count;
    int device_id;
    qs_awacs_objective_t objective;
} qs_awacs_workload_t;
typedef struct {
    qs_awacs_variant_t variant;
    qs_awacs_strategy_t strategy;
    size_t batch_chunk_size, polynomials_per_block;
    qs_awacs_launch_id_t launch_id;
    int supported, validated;
    char configuration_id[40];
} qs_awacs_configuration_t;
typedef struct {
    qs_awacs_policy_t policy;
    const char *policy_name;
    unsigned policy_version;
    int fallback_used;
    int status;
    qs_awacs_operation_t operation;
    size_t polynomial_count, batch_count, chunk_size;
    qs_awacs_strategy_t strategy;
    int calibrated;
    char reason[96];
    int device_id;
    char configuration_id[40];
} qs_awacs_decision_t;

typedef struct {
    double host_allocation_ms;
    double packing_ms;
    double device_allocation_ms;
    double host_to_device_ms;
    double device_compute_ms;
    double device_to_host_ms;
    double unpacking_ms;
    double free_ms;
    double end_to_end_ms;
} qs_cuda_matvec_timing_t;

/* Select/validate a supported host execution configuration. Returns 0 on success. */
int qs_awacs_select_configuration(const qs_awacs_workload_t *workload,
                                  qs_awacs_policy_t policy,
                                  qs_awacs_configuration_t *configuration,
                                  qs_awacs_decision_t *decision);
int qs_awacs_validate_configuration(const qs_awacs_workload_t *workload,
                                    const qs_awacs_configuration_t *configuration);
int qs_cuda_awacs_forward(const qs_poly_t *input, qs_poly_t *output, size_t count,
                          qs_awacs_policy_t policy, qs_awacs_objective_t objective,
                          size_t explicit_chunk_size, qs_awacs_decision_t *decision);
int qs_cuda_awacs_inverse(const qs_poly_t *input, qs_poly_t *output, size_t count,
                          qs_awacs_policy_t policy, qs_awacs_objective_t objective,
                          size_t explicit_chunk_size, qs_awacs_decision_t *decision);
int qs_cuda_awacs_poly_mul(const qs_poly_t *left, const qs_poly_t *right,
                           qs_poly_t *output, size_t count, qs_awacs_policy_t policy,
                           qs_awacs_objective_t objective, size_t explicit_chunk_size,
                           qs_awacs_decision_t *decision);

/* Host APIs return 0 on success and -1 on CUDA/runtime/argument failure. */
int qs_cuda_device_count(int *count);
int qs_cuda_set_device(int device);
int qs_cuda_modular(qs_cuda_mod_operation_t operation,
                    const int64_t *left, const int64_t *right,
                    int32_t *output, size_t count);
int qs_cuda_poly_reduce(const qs_poly_t *input, qs_poly_t *output);
int qs_cuda_poly_add(const qs_poly_t *left, const qs_poly_t *right,
                     qs_poly_t *output);
int qs_cuda_poly_sub(const qs_poly_t *left, const qs_poly_t *right,
                     qs_poly_t *output);
int qs_cuda_ntt_forward(const qs_poly_t *input, qs_poly_t *output);
int qs_cuda_ntt_inverse(const qs_poly_t *input, qs_poly_t *output);
/* Batch APIs use contiguous arrays of batch_count qs_poly_t values. */
int qs_cuda_ntt_forward_batch(const qs_poly_t *input, qs_poly_t *output,
                              size_t batch_count);
int qs_cuda_ntt_inverse_batch(const qs_poly_t *input, qs_poly_t *output,
                              size_t batch_count);
/* Multiply the 128 quadratic components of two NTT representations. */
int qs_cuda_ntt_multiply(const qs_poly_t *left, const qs_poly_t *right,
                         qs_poly_t *output);
int qs_cuda_poly_mul(const qs_poly_t *left, const qs_poly_t *right,
                     qs_poly_t *output);
/* Multiply corresponding entries in contiguous input/output arrays. */
int qs_cuda_poly_mul_batch(const qs_poly_t *left, const qs_poly_t *right,
                           qs_poly_t *output, size_t batch_count);
/* Benchmark-only matrix-vector workload. Performs one packed upload and one
 * result download; intermediate data stays on the device. */
int qs_cuda_matvec_ntt(const qs_matvec_key_t *keys, size_t key_count,
                       qs_matvec_result_t *results,
                       qs_cuda_matvec_timing_t *timing);

#ifdef __cplusplus
}
#endif

#endif
