#include "qs_cuda.h"

#include "gpu_memory.cuh"
#include "kernels/qs_cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr std::size_t polynomial_bytes = sizeof(qs_poly_t);

int release_all(void **allocations, std::size_t count, int status)
{
    for (std::size_t index = 0; index < count; ++index) {
        if (qs_cuda_release(allocations[index]) != 0) {
            status = -1;
        }
    }
    return status;
}

int run_polynomial_binary(const qs_poly_t *left, const qs_poly_t *right,
                          qs_poly_t *output, int operation)
{
    if (left == nullptr || right == nullptr || output == nullptr) {
        return -1;
    }
    void *allocations[3] = {nullptr, nullptr, nullptr};
    int status = 0;
    if (qs_cuda_allocate(&allocations[0], polynomial_bytes) != 0 ||
        qs_cuda_allocate(&allocations[1], polynomial_bytes) != 0 ||
        qs_cuda_allocate(&allocations[2], polynomial_bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    if (qs_cuda_copy_to_device(allocations[0], left, polynomial_bytes) != 0 ||
        qs_cuda_copy_to_device(allocations[1], right, polynomial_bytes) != 0 ||
        qs_cuda_report(qs_cuda_launch_poly(
            static_cast<const int16_t *>(allocations[0]),
            static_cast<const int16_t *>(allocations[1]),
            static_cast<int16_t *>(allocations[2]), operation, nullptr),
            "polynomial kernel launch") != 0 ||
        qs_cuda_copy_to_host(output, allocations[2], polynomial_bytes) != 0) {
        status = -1;
    }
cleanup:
    return release_all(allocations, 3U, status);
}

int run_transform(const qs_poly_t *input, qs_poly_t *output, bool inverse)
{
    if (input == nullptr || output == nullptr) {
        return -1;
    }
    void *allocations[2] = {nullptr, nullptr};
    int status = 0;
    if (qs_cuda_allocate(&allocations[0], polynomial_bytes) != 0 ||
        qs_cuda_allocate(&allocations[1], polynomial_bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    if (qs_cuda_copy_to_device(allocations[0], input, polynomial_bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    status = qs_cuda_report(inverse
        ? qs_cuda_launch_ntt_inverse(static_cast<const int16_t *>(allocations[0]),
                                     static_cast<int16_t *>(allocations[1]), nullptr)
        : qs_cuda_launch_ntt_forward(static_cast<const int16_t *>(allocations[0]),
                                     static_cast<int16_t *>(allocations[1]), nullptr),
        inverse ? "inverse NTT launch" : "forward NTT launch");
    if (status == 0) {
        status = qs_cuda_copy_to_host(output, allocations[1], polynomial_bytes);
    }
cleanup:
    return release_all(allocations, 2U, status);
}

int run_transform_batch(const qs_poly_t *input, qs_poly_t *output,
                        std::size_t batch_count, bool inverse)
{
    if (batch_count == 0U) return 0;
    if (input == nullptr || output == nullptr ||
        batch_count > std::numeric_limits<std::size_t>::max() / polynomial_bytes ||
        batch_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return -1;
    }
    const std::size_t bytes = batch_count * polynomial_bytes;
    void *allocations[2] = {nullptr, nullptr};
    int status = 0;
    if (qs_cuda_allocate(&allocations[0], bytes) != 0 ||
        qs_cuda_allocate(&allocations[1], bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    if (qs_cuda_copy_to_device(allocations[0], input, bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    status = qs_cuda_report(inverse
        ? qs_cuda_launch_ntt_inverse_batch(static_cast<const int16_t *>(allocations[0]),
                                           static_cast<int16_t *>(allocations[1]),
                                           batch_count, nullptr)
        : qs_cuda_launch_ntt_forward_batch(static_cast<const int16_t *>(allocations[0]),
                                           static_cast<int16_t *>(allocations[1]),
                                           batch_count, nullptr),
        inverse ? "batched inverse NTT launch" : "batched forward NTT launch");
    if (status == 0) status = qs_cuda_copy_to_host(output, allocations[1], bytes);
cleanup:
    return release_all(allocations, 2U, status);
}

int run_ntt_binary(const qs_poly_t *left, const qs_poly_t *right,
                   qs_poly_t *output, bool complete_polynomial_product)
{
    if (left == nullptr || right == nullptr || output == nullptr) {
        return -1;
    }
    void *allocations[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const std::size_t allocation_count = complete_polynomial_product ? 6U : 3U;
    int status = 0;
    for (std::size_t index = 0; index < allocation_count; ++index) {
        if (qs_cuda_allocate(&allocations[index], polynomial_bytes) != 0) {
            status = -1;
            goto cleanup;
        }
    }
    if (qs_cuda_copy_to_device(allocations[0], left, polynomial_bytes) != 0 ||
        qs_cuda_copy_to_device(allocations[1], right, polynomial_bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    if (complete_polynomial_product) {
        status = qs_cuda_report(qs_cuda_launch_poly_mul(
            static_cast<const int16_t *>(allocations[0]),
            static_cast<const int16_t *>(allocations[1]),
            static_cast<int16_t *>(allocations[2]),
            static_cast<int16_t *>(allocations[3]),
            static_cast<int16_t *>(allocations[4]),
            static_cast<int16_t *>(allocations[5]), nullptr), "polynomial product launch");
    } else {
        status = qs_cuda_report(qs_cuda_launch_ntt_multiply(
            static_cast<const int16_t *>(allocations[0]),
            static_cast<const int16_t *>(allocations[1]),
            static_cast<int16_t *>(allocations[2]), nullptr), "NTT base multiplication launch");
    }
    if (status == 0) {
        status = qs_cuda_copy_to_host(output, allocations[2], polynomial_bytes);
    }
cleanup:
    return release_all(allocations, allocation_count, status);
}

int run_poly_mul_batch(const qs_poly_t *left, const qs_poly_t *right,
                       qs_poly_t *output, std::size_t batch_count)
{
    if (batch_count == 0U) return 0;
    if (left == nullptr || right == nullptr || output == nullptr ||
        batch_count > std::numeric_limits<std::size_t>::max() / polynomial_bytes ||
        batch_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) return -1;
    const std::size_t bytes = batch_count * polynomial_bytes;
    void *allocations[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int status = 0;
    for (std::size_t i = 0; i < 5U; ++i) {
        if (qs_cuda_allocate(&allocations[i], bytes) != 0) { status = -1; goto cleanup; }
    }
    if (qs_cuda_copy_to_device(allocations[0], left, bytes) != 0 ||
        qs_cuda_copy_to_device(allocations[1], right, bytes) != 0 ||
        qs_cuda_report(qs_cuda_launch_poly_mul_batch(
            static_cast<const int16_t *>(allocations[0]),
            static_cast<const int16_t *>(allocations[1]),
            static_cast<int16_t *>(allocations[2]),
            static_cast<int16_t *>(allocations[3]),
            static_cast<int16_t *>(allocations[4]),
            static_cast<int16_t *>(allocations[2]), batch_count, nullptr),
            "batched polynomial product launch") != 0 ||
        qs_cuda_copy_to_host(output, allocations[2], bytes) != 0) status = -1;
cleanup:
    return release_all(allocations, 5U, status);
}

} // namespace

extern "C" int qs_cuda_device_count(int *count)
{
    if (count == nullptr) {
        return -1;
    }
    const cudaError_t result = cudaGetDeviceCount(count);
    if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver) {
        *count = 0;
        (void)cudaGetLastError();
        return 0;
    }
    return qs_cuda_report(result, "cudaGetDeviceCount");
}

extern "C" int qs_cuda_set_device(int device)
{
    int count = 0;
    if (device < 0 || qs_cuda_device_count(&count) != 0 || device >= count) return -1;
    return qs_cuda_report(cudaSetDevice(device), "cudaSetDevice");
}

extern "C" int qs_cuda_modular(qs_cuda_mod_operation_t operation,
                               const int64_t *left, const int64_t *right,
                               int32_t *output, std::size_t count)
{
    if ((count != 0U && (left == nullptr || output == nullptr)) ||
        (operation != QS_CUDA_MOD_REDUCE && operation != QS_CUDA_MOD_ADD &&
         operation != QS_CUDA_MOD_SUB && operation != QS_CUDA_MOD_MUL) ||
        (operation != QS_CUDA_MOD_REDUCE && count != 0U && right == nullptr)) {
        return -1;
    }
    if (count == 0U) {
        return 0;
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(int64_t)) {
        std::fprintf(stderr, "QuantumShield CUDA error: modular input count overflows byte size.\n");
        return -1;
    }
    void *allocations[3] = {nullptr, nullptr, nullptr};
    int status = 0;
    const std::size_t input_bytes = count * sizeof(int64_t);
    const std::size_t output_bytes = count * sizeof(int32_t);
    if (qs_cuda_allocate(&allocations[0], input_bytes) != 0 ||
        (operation != QS_CUDA_MOD_REDUCE && qs_cuda_allocate(&allocations[1], input_bytes) != 0) ||
        qs_cuda_allocate(&allocations[2], output_bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    if (qs_cuda_copy_to_device(allocations[0], left, input_bytes) != 0 ||
        (operation != QS_CUDA_MOD_REDUCE &&
         qs_cuda_copy_to_device(allocations[1], right, input_bytes) != 0) ||
        qs_cuda_report(qs_cuda_launch_modular(
            static_cast<const int64_t *>(allocations[0]),
            static_cast<const int64_t *>(allocations[1]),
            static_cast<int32_t *>(allocations[2]), count,
            static_cast<int>(operation), nullptr), "modular kernel launch") != 0 ||
        qs_cuda_copy_to_host(output, allocations[2], output_bytes) != 0) {
        status = -1;
    }
cleanup:
    return release_all(allocations, 3U, status);
}

extern "C" int qs_cuda_poly_reduce(const qs_poly_t *input, qs_poly_t *output)
{
    if (input == nullptr || output == nullptr) {
        return -1;
    }
    void *allocations[2] = {nullptr, nullptr};
    int status = 0;
    if (qs_cuda_allocate(&allocations[0], polynomial_bytes) != 0 ||
        qs_cuda_allocate(&allocations[1], polynomial_bytes) != 0) {
        status = -1;
        goto cleanup;
    }
    if (qs_cuda_copy_to_device(allocations[0], input, polynomial_bytes) != 0 ||
        qs_cuda_report(qs_cuda_launch_poly_reduce(
            static_cast<const int16_t *>(allocations[0]),
            static_cast<int16_t *>(allocations[1]), nullptr), "polynomial reduction launch") != 0 ||
        qs_cuda_copy_to_host(output, allocations[1], polynomial_bytes) != 0) {
        status = -1;
    }
cleanup:
    return release_all(allocations, 2U, status);
}

extern "C" int qs_cuda_poly_add(const qs_poly_t *left, const qs_poly_t *right,
                                qs_poly_t *output)
{
    return run_polynomial_binary(left, right, output, 1);
}

extern "C" int qs_cuda_poly_sub(const qs_poly_t *left, const qs_poly_t *right,
                                qs_poly_t *output)
{
    return run_polynomial_binary(left, right, output, 2);
}

extern "C" int qs_cuda_ntt_forward(const qs_poly_t *input, qs_poly_t *output)
{
    return run_transform(input, output, false);
}

extern "C" int qs_cuda_ntt_inverse(const qs_poly_t *input, qs_poly_t *output)
{
    return run_transform(input, output, true);
}

extern "C" int qs_cuda_ntt_forward_batch(const qs_poly_t *input, qs_poly_t *output,
                                          size_t batch_count)
{
    return run_transform_batch(input, output, batch_count, false);
}

extern "C" int qs_cuda_ntt_inverse_batch(const qs_poly_t *input, qs_poly_t *output,
                                          size_t batch_count)
{
    return run_transform_batch(input, output, batch_count, true);
}

extern "C" int qs_cuda_ntt_multiply(const qs_poly_t *left, const qs_poly_t *right,
                                    qs_poly_t *output)
{
    return run_ntt_binary(left, right, output, false);
}

extern "C" int qs_cuda_poly_mul(const qs_poly_t *left, const qs_poly_t *right,
                                qs_poly_t *output)
{
    return run_ntt_binary(left, right, output, true);
}

extern "C" int qs_cuda_poly_mul_batch(const qs_poly_t *left, const qs_poly_t *right,
                                       qs_poly_t *output, size_t batch_count)
{
    return run_poly_mul_batch(left, right, output, batch_count);
}

namespace {
bool format_awacs_decision_id(char *destination, size_t destination_size,
                              qs_awacs_variant_t variant, size_t chunk_size)
{
    const char *prefix = variant == QS_AWACS_SINGLE
        ? "single-fixed128x256-c" : "batch-fixed128x256-c";
    char chunk_text[sizeof(size_t) * 3 + 1];
    const int chunk_length = std::snprintf(chunk_text, sizeof(chunk_text), "%zu", chunk_size);
    if (chunk_length < 0 || static_cast<size_t>(chunk_length) >= sizeof(chunk_text)) return false;
    const size_t prefix_length = std::strlen(prefix);
    const size_t suffix_length = static_cast<size_t>(chunk_length);
    if (prefix_length >= destination_size || suffix_length >= destination_size - prefix_length) return false;
    std::memcpy(destination, prefix, prefix_length);
    std::memcpy(destination + prefix_length, chunk_text, suffix_length + 1);
    return true;
}

int awacs_execute_transform(const qs_poly_t *input, qs_poly_t *output, size_t count,
                            bool inverse, qs_awacs_policy_t policy,
                            qs_awacs_objective_t objective, size_t explicit_chunk,
                            qs_awacs_decision_t *decision)
{
    if(count==0 || !input || !output || count>std::numeric_limits<size_t>::max()/polynomial_bytes) return -1;
    int device=0; if(cudaGetDevice(&device)!=cudaSuccess) return -1;
    qs_awacs_workload_t w{inverse?QS_AWACS_INVERSE_NTT:QS_AWACS_FORWARD_NTT,
        count,count,256,device,objective}; qs_awacs_configuration_t c{}; qs_awacs_decision_t d{};
    if(qs_awacs_select_configuration(&w,policy,&c,&d)!=0) return -1;
    if(explicit_chunk){ if(explicit_chunk>count) return -1; c.batch_chunk_size=explicit_chunk; d.chunk_size=explicit_chunk;
        if (!format_awacs_decision_id(c.configuration_id, sizeof(c.configuration_id), c.variant, explicit_chunk) ||
            !format_awacs_decision_id(d.configuration_id, sizeof(d.configuration_id), c.variant, explicit_chunk)) return -1; }
    if(qs_awacs_validate_configuration(&w,&c)!=0) return -1;
    if(decision)*decision=d;
    if(count==1) return inverse?run_transform(input,output,true):run_transform(input,output,false);
    const size_t cap=c.batch_chunk_size, bytes=cap*polynomial_bytes;
    void *di=nullptr,*doo=nullptr; if(qs_cuda_allocate(&di,bytes)||qs_cuda_allocate(&doo,bytes)){qs_cuda_release(di);qs_cuda_release(doo);return -1;}
    int status=0;
    for(size_t off=0;off<count && status==0;){size_t n=count-off<cap?count-off:cap;size_t nb=n*polynomial_bytes;
        if(qs_cuda_copy_to_device(di,input+off,nb)!=0 || qs_cuda_report(inverse?
          qs_cuda_launch_ntt_inverse_batch((int16_t*)di,(int16_t*)doo,n,nullptr):
          qs_cuda_launch_ntt_forward_batch((int16_t*)di,(int16_t*)doo,n,nullptr),"AWACS transform")!=0 ||
          qs_cuda_copy_to_host(output+off,doo,nb)!=0) status=-1;
        off+=n;
    }
    qs_cuda_release(di); qs_cuda_release(doo); return status;
}
int awacs_execute_product(const qs_poly_t *left,const qs_poly_t *right,qs_poly_t *output,
    size_t count,qs_awacs_policy_t policy,qs_awacs_objective_t objective,size_t explicit_chunk,
    qs_awacs_decision_t *decision)
{
    if(count==0 || !left || !right || !output || count>std::numeric_limits<size_t>::max()/polynomial_bytes) return -1;
    int device=0; if(cudaGetDevice(&device)!=cudaSuccess) return -1;
    qs_awacs_workload_t w{QS_AWACS_POLY_MULTIPLY,count,count,256,device,objective};
    qs_awacs_configuration_t c{}; qs_awacs_decision_t d{};
    if(qs_awacs_select_configuration(&w,policy,&c,&d)!=0) return -1;
    if(explicit_chunk){if(explicit_chunk>count)return -1;c.batch_chunk_size=explicit_chunk;d.chunk_size=explicit_chunk;
        if (!format_awacs_decision_id(c.configuration_id, sizeof(c.configuration_id), c.variant, explicit_chunk) ||
            !format_awacs_decision_id(d.configuration_id, sizeof(d.configuration_id), c.variant, explicit_chunk)) return -1;}
    if(qs_awacs_validate_configuration(&w,&c)!=0)return -1;
    if(decision)*decision=d;
    if(count==1)return run_ntt_binary(left,right,output,true);
    const size_t cap=c.batch_chunk_size,bytes=cap*polynomial_bytes; void *a=nullptr,*b=nullptr,*o=nullptr,*an=nullptr,*bn=nullptr;
    if(qs_cuda_allocate(&a,bytes)||qs_cuda_allocate(&b,bytes)||qs_cuda_allocate(&o,bytes)||qs_cuda_allocate(&an,bytes)||qs_cuda_allocate(&bn,bytes)){
        qs_cuda_release(a);qs_cuda_release(b);qs_cuda_release(o);qs_cuda_release(an);qs_cuda_release(bn);return -1;}
    int status=0;
    for(size_t off=0;off<count && status==0;){size_t n=count-off<cap?count-off:cap,nb=n*polynomial_bytes;
        if(qs_cuda_copy_to_device(a,left+off,nb)!=0||qs_cuda_copy_to_device(b,right+off,nb)!=0||
           qs_cuda_report(qs_cuda_launch_poly_mul_batch((int16_t*)a,(int16_t*)b,(int16_t*)o,
             (int16_t*)an,(int16_t*)bn,(int16_t*)o,n,nullptr),"AWACS product")!=0||
           qs_cuda_copy_to_host(output+off,o,nb)!=0)status=-1; off+=n;
    }
    qs_cuda_release(a);qs_cuda_release(b);qs_cuda_release(o);qs_cuda_release(an);qs_cuda_release(bn);return status;
}
}

extern "C" int qs_cuda_awacs_forward(const qs_poly_t*i,qs_poly_t*o,size_t n,qs_awacs_policy_t p,qs_awacs_objective_t x,size_t c,qs_awacs_decision_t*d){return awacs_execute_transform(i,o,n,false,p,x,c,d);}
extern "C" int qs_cuda_awacs_inverse(const qs_poly_t*i,qs_poly_t*o,size_t n,qs_awacs_policy_t p,qs_awacs_objective_t x,size_t c,qs_awacs_decision_t*d){return awacs_execute_transform(i,o,n,true,p,x,c,d);}
extern "C" int qs_cuda_awacs_poly_mul(const qs_poly_t*a,const qs_poly_t*b,qs_poly_t*o,size_t n,qs_awacs_policy_t p,qs_awacs_objective_t x,size_t c,qs_awacs_decision_t*d){return awacs_execute_product(a,b,o,n,p,x,c,d);}
