#include "qs_cuda.h"
#include "qs_math.h"
#include "qs_ntt.h"
#include "kernels/qs_cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <initializer_list>
#include <vector>

namespace {

uint32_t next_random(uint32_t &state)
{
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

int report_poly_mismatch(const char *operation, int coefficient,
                         int32_t expected, int32_t actual,
                         uint32_t seed, const qs_poly_t &input,
                         const qs_poly_t *second_input)
{
    if (expected == actual) {
        return 0;
    }
    std::fprintf(stderr,
        "CUDA mismatch: operation=%s stage=final coefficient=%d expected=%d actual=%d seed=%" PRIu32 "\ninput=",
        operation, coefficient, expected, actual, seed);
    for (int index = 0; index < 256; ++index) {
        std::fprintf(stderr, "%s%d", index == 0 ? "[" : ",", input.coefficients[index]);
    }
    std::fprintf(stderr, "]\n");
    if (second_input != nullptr) {
        std::fprintf(stderr, "input_b=");
        for (int index = 0; index < 256; ++index) {
            std::fprintf(stderr, "%s%d", index == 0 ? "[" : ",",
                         second_input->coefficients[index]);
        }
        std::fprintf(stderr, "]\n");
    }
    return 1;
}

int check_poly(const char *operation, const qs_poly_t &expected,
               const qs_poly_t &actual, uint32_t seed, const qs_poly_t &input,
               const qs_poly_t *second_input = nullptr)
{
    for (int index = 0; index < 256; ++index) {
        if (expected.coefficients[index] != actual.coefficients[index]) {
            return report_poly_mismatch(operation, index, expected.coefficients[index],
                                        actual.coefficients[index], seed, input, second_input);
        }
    }
    return 0;
}

bool same_batch(const qs_poly_t *expected, const qs_poly_t *actual,
                std::size_t batch_count, const char *operation)
{
    for (std::size_t polynomial = 0; polynomial < batch_count; ++polynomial) {
        for (int coefficient = 0; coefficient < 256; ++coefficient) {
            if (expected[polynomial].coefficients[coefficient] !=
                actual[polynomial].coefficients[coefficient]) {
                std::fprintf(stderr,
                    "CUDA mismatch: operation=%s polynomial=%zu coefficient=%d expected=%d actual=%d\n",
                    operation, polynomial, coefficient,
                    expected[polynomial].coefficients[coefficient],
                    actual[polynomial].coefficients[coefficient]);
                return false;
            }
        }
    }
    return true;
}

void report_awacs_status(const char *operation, qs_awacs_policy_t policy,
                         std::size_t batch_count, std::size_t chunk_size, int status)
{
    std::fprintf(stderr,
        "AWACS failure: operation=%s policy=%s batch_count=%zu chunk_size=%zu return_status=%d\n",
        operation, policy == QS_AWACS_FIXED ? "fixed" : "rule-based",
        batch_count, chunk_size, status);
}

void report_awacs_assertion(const char *assertion, const qs_awacs_workload_t &workload,
                            qs_awacs_policy_t policy, std::size_t chunk_size, int status)
{
    std::fprintf(stderr,
        "AWACS selector failure: assertion=%s operation=%d policy=%s batch_count=%zu chunk_size=%zu return_status=%d device=%d coefficients=%zu\n",
        assertion, static_cast<int>(workload.operation),
        policy == QS_AWACS_FIXED ? "fixed" : "rule-based", workload.batch_count,
        chunk_size, status, workload.device_id, workload.coefficient_count);
}

int run_cuda_tests()
{
    int failures = 0;
    constexpr uint32_t test_seed = 0x51A7E123U;

    int current_device=0;
    const cudaError_t current_device_status = cudaGetDevice(&current_device);
    if(current_device_status!=cudaSuccess) {
        std::fprintf(stderr,"CUDA test setup failure: operation=cudaGetDevice status=%d (%s)\n",
                     static_cast<int>(current_device_status),cudaGetErrorString(current_device_status)); return 1;
    }
    qs_awacs_workload_t aw{QS_AWACS_POLY_MULTIPLY,17,17,256,current_device,QS_AWACS_THROUGHPUT};
    qs_awacs_configuration_t ac{}; qs_awacs_decision_t ad{};
    int selector_status=qs_awacs_select_configuration(&aw,QS_AWACS_FIXED,&ac,&ad);
    if(selector_status!=0 || ac.batch_chunk_size!=17 || ac.variant!=QS_AWACS_BATCH) {
        report_awacs_assertion("fixed selector expected chunk=17 batch variant",aw,QS_AWACS_FIXED,ac.batch_chunk_size,selector_status); return 1;
    }
    selector_status=qs_awacs_validate_configuration(&aw,&ac);
    if(selector_status!=0) { report_awacs_assertion("fixed configuration validation",aw,QS_AWACS_FIXED,ac.batch_chunk_size,selector_status); return 1; }
    qs_awacs_configuration_t rule{}; qs_awacs_decision_t rd{};
    selector_status=qs_awacs_select_configuration(&aw,QS_AWACS_RULE_BASED,&rule,&rd);
    if(selector_status!=0 || rule.batch_chunk_size!=16 || std::strcmp(rule.configuration_id,"batch-fixed128x256-c16")!=0) {
        report_awacs_assertion("throughput selector expected chunk=16 configuration=batch-fixed128x256-c16",aw,QS_AWACS_RULE_BASED,rule.batch_chunk_size,selector_status); return 1;
    }
    qs_awacs_workload_t invalid=aw; invalid.coefficient_count=255;
    selector_status=qs_awacs_select_configuration(&invalid,QS_AWACS_FIXED,&ac,&ad); if(selector_status==0){ report_awacs_assertion("reject coefficient_count=255",invalid,QS_AWACS_FIXED,0,selector_status); return 1; }
    invalid=aw; invalid.operation=static_cast<qs_awacs_operation_t>(99);
    selector_status=qs_awacs_select_configuration(&invalid,QS_AWACS_FIXED,&ac,&ad); if(selector_status==0){ report_awacs_assertion("reject invalid operation",invalid,QS_AWACS_FIXED,0,selector_status); return 1; }
    invalid=aw; invalid.polynomial_count=0; invalid.batch_count=0;
    selector_status=qs_awacs_select_configuration(&invalid,QS_AWACS_FIXED,&ac,&ad); if(selector_status==0){ report_awacs_assertion("reject zero batch",invalid,QS_AWACS_FIXED,0,selector_status); return 1; }
    rule.launch_id=static_cast<qs_awacs_launch_id_t>(99);
    selector_status=qs_awacs_validate_configuration(&aw,&rule); if(selector_status==0){ report_awacs_assertion("reject invalid launch id",aw,QS_AWACS_RULE_BASED,rule.batch_chunk_size,selector_status); return 1; }

    const int64_t modular_left[] = {INT64_MIN, INT64_MAX, -3329, -1, 0, 1, 3328, 3329, 5000};
    const int64_t modular_right[] = {-7, 19, INT64_MIN, INT64_MAX, 0, -1, 2, 3, -4000};
    constexpr std::size_t modular_count = sizeof(modular_left) / sizeof(modular_left[0]);
    int32_t modular_output[modular_count]{};
    for (qs_cuda_mod_operation_t operation : {QS_CUDA_MOD_REDUCE, QS_CUDA_MOD_ADD,
                                               QS_CUDA_MOD_SUB, QS_CUDA_MOD_MUL}) {
        if (qs_cuda_modular(operation, modular_left, modular_right,
                            modular_output, modular_count) != 0) {
            return 1;
        }
        for (std::size_t index = 0; index < modular_count; ++index) {
            int32_t expected = 0;
            switch (operation) {
            case QS_CUDA_MOD_REDUCE: expected = qs_mod_reduce(modular_left[index]); break;
            case QS_CUDA_MOD_ADD: expected = qs_mod_add(modular_left[index], modular_right[index]); break;
            case QS_CUDA_MOD_SUB: expected = qs_mod_sub(modular_left[index], modular_right[index]); break;
            case QS_CUDA_MOD_MUL: expected = qs_mod_mul(modular_left[index], modular_right[index]); break;
            }
            if (modular_output[index] != expected) {
                std::fprintf(stderr,
                    "CUDA mismatch: operation=modular-%d index=%zu left=%" PRId64
                    " right=%" PRId64 " expected=%d actual=%d\n",
                    static_cast<int>(operation), index, modular_left[index],
                    modular_right[index], expected, modular_output[index]);
                ++failures;
            }
        }
    }

    for (int case_index = 0; case_index < 6; ++case_index) {
        uint32_t state = test_seed + static_cast<uint32_t>(case_index);
        const uint32_t case_seed = state;
        qs_poly_t left{};
        qs_poly_t right{};
        qs_poly_t gpu{};
        qs_poly_t cpu{};
        for (int index = 0; index < 256; ++index) {
            if (case_index == 0) {
                left.coefficients[index] = 0;
                right.coefficients[index] = 0;
            } else if (case_index == 1) {
                left.coefficients[index] = (index % 2 == 0) ? INT16_MIN : INT16_MAX;
                right.coefficients[index] = (index % 3 == 0) ? 3328 : -1;
            } else {
                left.coefficients[index] = static_cast<int16_t>(
                    static_cast<int32_t>(next_random(state) % 65536U) - 32768);
                right.coefficients[index] = static_cast<int16_t>(
                    static_cast<int32_t>(next_random(state) % 65536U) - 32768);
            }
        }

        if (qs_cuda_poly_reduce(&left, &gpu) != 0) return 1;
        for (int index = 0; index < 256; ++index) {
            cpu.coefficients[index] = static_cast<qs_coeff_t>(qs_mod_reduce(left.coefficients[index]));
        }
        failures += check_poly("polynomial-reduce", cpu, gpu, case_seed, left);

        if (qs_cuda_poly_add(&left, &right, &gpu) != 0 ||
            qs_poly_add(&left, &right, &cpu) != 0) return 1;
        failures += check_poly("polynomial-add", cpu, gpu, case_seed, left, &right);

        if (qs_cuda_poly_sub(&left, &right, &gpu) != 0 ||
            qs_poly_sub(&left, &right, &cpu) != 0) return 1;
        failures += check_poly("polynomial-subtract", cpu, gpu, case_seed, left, &right);

        if (qs_cuda_ntt_forward(&left, &gpu) != 0 ||
            qs_ntt_forward(&left, &cpu) != 0) return 1;
        failures += check_poly("forward-ntt", cpu, gpu, case_seed, left);

        qs_poly_t gpu_round_trip{};
        if (qs_cuda_ntt_inverse(&gpu, &gpu_round_trip) != 0) return 1;
        for (int index = 0; index < 256; ++index) {
            const int32_t reduced_input = qs_mod_reduce(left.coefficients[index]);
            if (gpu_round_trip.coefficients[index] != reduced_input) {
                failures += report_poly_mismatch("forward-inverse-round-trip",
                    index, reduced_input, gpu_round_trip.coefficients[index],
                    case_seed, left, nullptr);
                break;
            }
        }

        if (qs_cuda_ntt_inverse(&left, &gpu) != 0 ||
            qs_ntt_inverse(&left, &cpu) != 0) return 1;
        failures += check_poly("inverse-ntt", cpu, gpu, case_seed, left);

        qs_poly_t left_ntt{};
        qs_poly_t right_ntt{};
        if (qs_ntt_forward(&left, &left_ntt) != 0 ||
            qs_ntt_forward(&right, &right_ntt) != 0 ||
            qs_cuda_ntt_multiply(&left_ntt, &right_ntt, &gpu) != 0 ||
            qs_ntt_multiply(&left_ntt, &right_ntt, &cpu) != 0) return 1;
        failures += check_poly("quadratic-base-multiply", cpu, gpu, case_seed,
                               left_ntt, &right_ntt);

        if (qs_cuda_poly_mul(&left, &right, &gpu) != 0 ||
            qs_poly_mul(&left, &right, &cpu) != 0) return 1;
        failures += check_poly("full-negacyclic-polynomial-multiply", cpu, gpu,
                               case_seed, left, &right);
    }

    constexpr std::size_t batch_sizes[] = {1U, 2U, 3U, 4U, 8U, 16U, 17U, 32U, 64U};
    for (std::size_t batch_count : batch_sizes) {
        std::vector<qs_poly_t> inputs(batch_count);
        std::vector<qs_poly_t> gpu_forward(batch_count);
        std::vector<qs_poly_t> gpu_inverse(batch_count);
        std::vector<qs_poly_t> gpu_round_trip(batch_count);
        std::vector<qs_poly_t> cpu_result(batch_count);
        std::vector<qs_poly_t> right(batch_count);
        std::vector<qs_poly_t> gpu_products(batch_count);
        std::vector<qs_poly_t> cpu_products(batch_count);
        for (std::size_t polynomial = 0; polynomial < batch_count; ++polynomial) {
            uint32_t state = test_seed ^ static_cast<uint32_t>(polynomial * 0x9E3779B9U);
            uint32_t right_state = state ^ 0xA5A5A5A5U;
            for (int coefficient = 0; coefficient < 256; ++coefficient) {
                if (polynomial == 0U && coefficient < 4) {
                    const int16_t edges[] = {INT16_MIN, INT16_MAX, -3329, 3329};
                    inputs[polynomial].coefficients[coefficient] = edges[coefficient];
                } else {
                    inputs[polynomial].coefficients[coefficient] = static_cast<int16_t>(
                        static_cast<int32_t>(next_random(state) % 65536U) - 32768);
                }
                if (polynomial == 0U && coefficient < 4) {
                    const int16_t edges[] = {INT16_MAX, INT16_MIN, 3328, -3329};
                    right[polynomial].coefficients[coefficient] = edges[coefficient];
                } else {
                    right[polynomial].coefficients[coefficient] = static_cast<int16_t>(
                        static_cast<int32_t>(next_random(right_state) % 65536U) - 32768);
                }
            }
            if (qs_poly_mul(&inputs[polynomial], &right[polynomial],
                            &cpu_products[polynomial]) != 0) return 1;
        }
        if (qs_cuda_poly_mul_batch(inputs.data(), right.data(), gpu_products.data(),
                                   batch_count) != 0) {
            std::fprintf(stderr, "Batched CUDA polynomial product launch failed for batch=%zu\n", batch_count);
            return 1;
        }
        for (std::size_t polynomial = 0; polynomial < batch_count; ++polynomial) {
            failures += check_poly("batched-polynomial-multiply", cpu_products[polynomial],
                                   gpu_products[polynomial],
                                   test_seed ^ static_cast<uint32_t>(polynomial),
                                   inputs[polynomial], &right[polynomial]);
        }
        if (batch_count == 1U) {
            qs_poly_t single{};
            if (qs_cuda_poly_mul(&inputs[0], &right[0], &single) != 0) return 1;
            failures += check_poly("batch-one-polynomial-multiply", single,
                                   gpu_products[0], test_seed, inputs[0], &right[0]);
        }
        if (qs_cuda_ntt_forward_batch(inputs.data(), gpu_forward.data(), batch_count) != 0 ||
            qs_cuda_ntt_inverse_batch(inputs.data(), gpu_inverse.data(), batch_count) != 0 ||
            qs_cuda_ntt_inverse_batch(gpu_forward.data(), gpu_round_trip.data(), batch_count) != 0) {
            std::fprintf(stderr, "Batched CUDA NTT launch failed for batch=%zu\n", batch_count);
            return 1;
        }
        for (std::size_t polynomial = 0; polynomial < batch_count; ++polynomial) {
            const uint32_t seed = test_seed ^ static_cast<uint32_t>(polynomial * 0x9E3779B9U);
            if (qs_ntt_forward(&inputs[polynomial], &cpu_result[polynomial]) != 0) return 1;
            failures += check_poly("batched-forward-ntt", cpu_result[polynomial],
                                   gpu_forward[polynomial], seed, inputs[polynomial]);
            if (qs_ntt_inverse(&inputs[polynomial], &cpu_result[polynomial]) != 0) return 1;
            failures += check_poly("batched-inverse-ntt", cpu_result[polynomial],
                                   gpu_inverse[polynomial], seed, inputs[polynomial]);
            qs_poly_t reduced{};
            for (int coefficient = 0; coefficient < 256; ++coefficient) {
                reduced.coefficients[coefficient] = static_cast<qs_coeff_t>(
                    qs_mod_reduce(inputs[polynomial].coefficients[coefficient]));
            }
            failures += check_poly("batched-round-trip", reduced, gpu_round_trip[polynomial], seed,
                                   inputs[polynomial]);
        }
        if(batch_count==3U || batch_count==17U || batch_count==64U){
            std::vector<qs_poly_t> chunked(batch_count);
            const std::vector<size_t> valid_chunks = batch_count == 3U
                ? std::vector<size_t>{1,2,3,0}
                : std::vector<size_t>{1,2,3,16,batch_count,0};
            for(size_t chunk: valid_chunks){
                const size_t effective=chunk;
                int awacs_status=qs_cuda_awacs_forward(inputs.data(),chunked.data(),batch_count,QS_AWACS_FIXED,QS_AWACS_LATENCY,effective,nullptr);
                if(awacs_status!=0){report_awacs_status("chunked-forward-ntt",QS_AWACS_FIXED,batch_count,effective,awacs_status);return 1;}
                if(!same_batch(gpu_forward.data(),chunked.data(),batch_count,"AWACS chunked forward")) { std::fprintf(stderr,"AWACS mismatch context: operation=chunked-forward-ntt policy=fixed batch_count=%zu chunk_size=%zu\n",batch_count,effective); ++failures; }
                awacs_status=qs_cuda_awacs_inverse(inputs.data(),chunked.data(),batch_count,QS_AWACS_FIXED,QS_AWACS_LATENCY,effective,nullptr);
                if(awacs_status!=0){report_awacs_status("chunked-inverse-ntt",QS_AWACS_FIXED,batch_count,effective,awacs_status);return 1;}
                if(!same_batch(gpu_inverse.data(),chunked.data(),batch_count,"AWACS chunked inverse")) { std::fprintf(stderr,"AWACS mismatch context: operation=chunked-inverse-ntt policy=fixed batch_count=%zu chunk_size=%zu\n",batch_count,effective); ++failures; }
            }
            const size_t invalid_chunk=batch_count+1;
            const int invalid_chunk_status=qs_cuda_awacs_forward(inputs.data(),chunked.data(),batch_count,
                QS_AWACS_FIXED,QS_AWACS_LATENCY,invalid_chunk,nullptr);
            if(invalid_chunk_status==0){ std::fprintf(stderr,"AWACS accepted forward chunk=%zu for batch_count=%zu\n",invalid_chunk,batch_count); ++failures; }
            const int invalid_inverse_status=qs_cuda_awacs_inverse(inputs.data(),chunked.data(),batch_count,
                QS_AWACS_FIXED,QS_AWACS_LATENCY,invalid_chunk,nullptr);
            if(invalid_inverse_status==0){ std::fprintf(stderr,"AWACS accepted inverse chunk=%zu for batch_count=%zu\n",invalid_chunk,batch_count); ++failures; }
        }
        if(batch_count==3U || batch_count==17U || batch_count==64U){
            std::vector<qs_poly_t> chunked(batch_count);
            const std::vector<size_t> valid_chunks = batch_count == 3U
                ? std::vector<size_t>{1,2,3,0}
                : std::vector<size_t>{1,2,3,16,batch_count,0};
            for(size_t chunk: valid_chunks){
                const size_t effective=chunk;
                const int awacs_status=qs_cuda_awacs_poly_mul(inputs.data(),right.data(),chunked.data(),batch_count,QS_AWACS_FIXED,QS_AWACS_LATENCY,effective,nullptr);
                if(awacs_status!=0){report_awacs_status("chunked-polynomial-multiply",QS_AWACS_FIXED,batch_count,effective,awacs_status);return 1;}
                if(!same_batch(gpu_products.data(),chunked.data(),batch_count,"AWACS chunked product")) { std::fprintf(stderr,"AWACS mismatch context: operation=chunked-polynomial-multiply policy=fixed batch_count=%zu chunk_size=%zu\n",batch_count,effective); ++failures; }
            }
            const size_t invalid_chunk=batch_count+1;
            const int invalid_chunk_status=qs_cuda_awacs_poly_mul(inputs.data(),right.data(),chunked.data(),batch_count,
                QS_AWACS_FIXED,QS_AWACS_LATENCY,invalid_chunk,nullptr);
            if(invalid_chunk_status==0){ std::fprintf(stderr,"AWACS accepted product chunk=%zu for batch_count=%zu\n",invalid_chunk,batch_count); ++failures; }
        }
        if (batch_count == 1U) {
            qs_poly_t single_forward{};
            qs_poly_t single_inverse{};
            if (qs_cuda_ntt_forward(&inputs[0], &single_forward) != 0 ||
                qs_cuda_ntt_inverse(&inputs[0], &single_inverse) != 0) return 1;
            failures += check_poly("batch-one-forward", single_forward,
                                   gpu_forward[0], test_seed, inputs[0]);
            failures += check_poly("batch-one-inverse", single_inverse,
                                   gpu_inverse[0], test_seed, inputs[0]);
        }
    }

    // Exercise the multi-polynomial forward launcher directly; it was previously
    // declared but had no test caller.
    {
        constexpr std::size_t multi_count = 17U;
        constexpr std::size_t polynomials_per_block = 4U;
        std::vector<qs_poly_t> input(multi_count), actual(multi_count), expected(multi_count);
        for (std::size_t p = 0; p < multi_count; ++p) {
            uint32_t state = test_seed ^ static_cast<uint32_t>(p * 0x9E3779B9U);
            for (int c = 0; c < 256; ++c)
                input[p].coefficients[c] = static_cast<int16_t>(
                    static_cast<int32_t>(next_random(state) % 65536U) - 32768);
            if (qs_ntt_forward(&input[p], &expected[p]) != 0) return 1;
        }
        int16_t *device_input = nullptr, *device_output = nullptr;
        const std::size_t bytes = multi_count * sizeof(qs_poly_t);
        if (cudaMalloc(reinterpret_cast<void **>(&device_input), bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&device_output), bytes) != cudaSuccess ||
            cudaMemcpy(device_input, input.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            qs_cuda_launch_ntt_forward_multi(device_input, device_output, multi_count,
                                             polynomials_per_block, nullptr) != cudaSuccess ||
            cudaMemcpy(actual.data(), device_output, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "Multi-polynomial forward NTT test launch/copy failed.\n");
            if (device_input != nullptr) (void)cudaFree(device_input);
            if (device_output != nullptr) (void)cudaFree(device_output);
            return 1;
        }
        for (std::size_t p = 0; p < multi_count; ++p)
            failures += check_poly("multi-polynomial-forward-ntt", expected[p], actual[p],
                                  test_seed ^ static_cast<uint32_t>(p), input[p]);
        (void)cudaFree(device_input);
        (void)cudaFree(device_output);
    }

    // Exact t=A*s+e equality against the serial C implementation, for all
    // requested parameter sizes and key batch counts.
    constexpr std::size_t matvec_key_counts[] = {1U, 16U, 17U, 256U, 1024U};
    for (int k = 2; k <= 4; ++k) {
        for (std::size_t key_count : matvec_key_counts) {
            std::vector<qs_matvec_key_t> keys(key_count);
            std::vector<qs_matvec_result_t> cpu(key_count), gpu(key_count);
            const uint64_t seed = UINT64_C(0x715A4D4154564543) ^
                static_cast<uint64_t>(key_count) ^ static_cast<uint64_t>(k);
            if (qs_matvec_generate(keys.data(), key_count, k, seed) != 0 ||
                qs_matvec_ntt(keys.data(), key_count, cpu.data()) != 0 ||
                qs_cuda_matvec_ntt(keys.data(), key_count, gpu.data(), nullptr) != 0) {
                std::fprintf(stderr, "CUDA matrix-vector execution failed: k=%d keys=%zu\n",
                             k, key_count);
                return 1;
            }
            for (std::size_t key = 0; key < key_count; ++key)
                for (int row = 0; row < k; ++row)
                    failures += check_poly("matrix-vector-t=A*s+e", cpu[key].value[row],
                        gpu[key].value[row], static_cast<uint32_t>(seed ^ key),
                        keys[key].secret[row]);
        }
    }
    return failures == 0 ? 0 : 1;
}

} // namespace

int main()
{
    int device_count = 0;
    if (qs_cuda_device_count(&device_count) != 0) {
        std::fprintf(stderr, "CUDA runtime is unavailable.\n");
        return 77;
    }
    if (device_count == 0) {
        std::puts("SKIP: no CUDA device is available.");
        return 77;
    }
    const int result = run_cuda_tests();
    std::fflush(nullptr);
    if (result == 0) {
        std::puts("All CUDA operations matched the CPU reference.");
    }
    return result;
}
