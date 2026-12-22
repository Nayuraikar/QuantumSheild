#include "qs_cuda.h"

#include "kernels/qs_cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <utility>

namespace {

constexpr std::size_t coefficients_per_polynomial = 256U;
constexpr std::size_t bytes_per_polynomial = sizeof(qs_poly_t);

struct MatvecWorkspace {
    std::unique_ptr<qs_poly_t[]> packed, compact;
    std::size_t packed_capacity=0,compact_capacity=0;
    int16_t *upload=nullptr,*left_ntt=nullptr,*right_ntt=nullptr,*product_ntt=nullptr,*products=nullptr,*accumulator=nullptr;
    std::size_t upload_capacity=0,product_capacity=0,row_capacity=0;
    cudaEvent_t start=nullptr,stop=nullptr;
};
MatvecWorkspace workspace;

bool checked_product(std::size_t a, std::size_t b, std::size_t *out)
{
    if (out == nullptr || (b != 0U && a > std::numeric_limits<std::size_t>::max() / b))
        return false;
    *out = a * b;
    return true;
}

int report(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return 0;
    std::fprintf(stderr, "CUDA matrix-vector %s failed: %s\n", operation,
                 cudaGetErrorString(status));
    return -1;
}

} // namespace

extern "C" int qs_cuda_matvec_ntt(const qs_matvec_key_t *keys, std::size_t key_count,
                                   qs_matvec_result_t *results,
                                   qs_cuda_matvec_timing_t *timing)
{
    if (timing != nullptr) *timing = qs_cuda_matvec_timing_t{};
    const auto total_start = std::chrono::steady_clock::now();
    if (key_count == 0U) return 0;
    if (keys == nullptr || results == nullptr) return -1;
    const int k = keys[0].k;
    if (k < 2 || k > QS_MATVEC_MAX_K) return -1;
    for (std::size_t key = 0; key < key_count; ++key)
        if (keys[key].k != k) return -1;

    const std::size_t ks = static_cast<std::size_t>(k);
    std::size_t matrix_products = 0U, row_polynomials = 0U;
    if (!checked_product(key_count, ks, &row_polynomials) ||
        !checked_product(row_polynomials, ks, &matrix_products) ||
        matrix_products > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        row_polynomials > static_cast<std::size_t>(std::numeric_limits<int>::max())) return -1;
    std::size_t product_bytes = 0U, row_bytes = 0U, packed_polynomials = 0U;
    if (!checked_product(matrix_products, bytes_per_polynomial, &product_bytes) ||
        !checked_product(row_polynomials, bytes_per_polynomial, &row_bytes) ||
        matrix_products > (std::numeric_limits<std::size_t>::max() - row_polynomials) / 2U)
        return -1;
    packed_polynomials = 2U * matrix_products + row_polynomials;
    std::size_t upload_bytes = 0U;
    if (!checked_product(packed_polynomials, bytes_per_polynomial, &upload_bytes)) return -1;

    /* Products are laid out by column, then key, then row. This lets each
       existing batched polynomial-add launch consume one contiguous column. */
    double host_free_ms=0.0;
    auto host_start = std::chrono::steady_clock::now();
    try {
        if (workspace.packed_capacity < packed_polynomials) {
            std::unique_ptr<qs_poly_t[]> next(new (std::nothrow) qs_poly_t[packed_polynomials]);
            if (!next) return -1;
            auto free_start=std::chrono::steady_clock::now();workspace.packed=std::move(next);
            host_free_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-free_start).count();
            workspace.packed_capacity=packed_polynomials;
        }
        if (workspace.compact_capacity < row_polynomials) {
            std::unique_ptr<qs_poly_t[]> next(new (std::nothrow) qs_poly_t[row_polynomials]);
            if (!next) return -1;
            auto free_start=std::chrono::steady_clock::now();workspace.compact=std::move(next);
            host_free_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-free_start).count();
            workspace.compact_capacity=row_polynomials;
        }
    } catch (const std::bad_alloc &) {
        return -1;
    }
    auto host_stop = std::chrono::steady_clock::now();
    if (timing) timing->host_allocation_ms=std::chrono::duration<double,std::milli>(host_stop-host_start).count()-host_free_ms;
    const auto pack_start=std::chrono::steady_clock::now();
    qs_poly_t *left = workspace.packed.get();
    qs_poly_t *right = left + matrix_products;
    qs_poly_t *error = right + matrix_products;
    for (int col = 0; col < k; ++col) {
        for (std::size_t key = 0; key < key_count; ++key) {
            for (int row = 0; row < k; ++row) {
                const std::size_t index = static_cast<std::size_t>(col) * row_polynomials +
                    key * ks + static_cast<std::size_t>(row);
                left[index] = keys[key].matrix[row][col];
                right[index] = keys[key].secret[col];
            }
        }
    }
    for (std::size_t key = 0; key < key_count; ++key)
        for (int row = 0; row < k; ++row)
            error[key * ks + static_cast<std::size_t>(row)] = keys[key].error[row];
    if(timing)timing->packing_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-pack_start).count();
    int16_t *&device_upload=workspace.upload,*&device_left_ntt=workspace.left_ntt,*&device_right_ntt=workspace.right_ntt,*&device_product_ntt=workspace.product_ntt,*&device_products=workspace.products,*&device_accumulator=workspace.accumulator;
    double device_free_ms=0.0;
    int status = 0;
    auto allocate = [&status](void **ptr, std::size_t bytes) {
        if (status == 0) status = report(cudaMalloc(ptr, bytes), "allocation");
    };
    const auto device_alloc_start=std::chrono::steady_clock::now();
    if(workspace.product_capacity<product_bytes){for(int16_t *p:{device_left_ntt,device_right_ntt,device_product_ntt,device_products})if(p){auto f=std::chrono::steady_clock::now();status=report(cudaFree(p),"reusable product buffer free");device_free_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-f).count();}device_left_ntt=device_right_ntt=device_product_ntt=device_products=nullptr;workspace.product_capacity=0;}
    auto replace=[&](int16_t **ptr,std::size_t *cap,std::size_t bytes){if(*ptr&&*cap>=bytes)return;if(*ptr){auto f=std::chrono::steady_clock::now();status=report(cudaFree(*ptr),"reusable buffer free");device_free_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-f).count();*ptr=nullptr;}if(status==0){allocate(reinterpret_cast<void **>(ptr),bytes);if(status==0)*cap=bytes;}};
    replace(&device_upload,&workspace.upload_capacity,upload_bytes);
    replace(&device_left_ntt,&workspace.product_capacity,product_bytes);
    replace(&device_right_ntt,&workspace.product_capacity,product_bytes);
    replace(&device_product_ntt,&workspace.product_capacity,product_bytes);
    replace(&device_products,&workspace.product_capacity,product_bytes);
    replace(&device_accumulator,&workspace.row_capacity,row_bytes);
    if(status==0&&workspace.start==nullptr)status=report(cudaEventCreate(&workspace.start),"compute-start event creation");
    if(status==0&&workspace.stop==nullptr)status=report(cudaEventCreate(&workspace.stop),"compute-stop event creation");
    if(timing)timing->device_allocation_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-device_alloc_start).count()-device_free_ms;
    if(timing)timing->free_ms=host_free_ms+device_free_ms;

    if (status == 0) {
        const auto start = std::chrono::steady_clock::now();
        status = report(cudaMemcpy(device_upload, workspace.packed.get(), upload_bytes,
                                   cudaMemcpyHostToDevice), "single packed upload");
        const auto stop = std::chrono::steady_clock::now();
        if (status == 0 && timing != nullptr)
            timing->host_to_device_ms =
                std::chrono::duration<double, std::milli>(stop - start).count();
    }
    if (status == 0) {
        const int16_t *device_left = device_upload;
        const int16_t *device_right = device_upload +
            matrix_products * coefficients_per_polynomial;
        const int16_t *device_error = device_upload +
            2U * matrix_products * coefficients_per_polynomial;
        status = report(cudaEventRecord(workspace.start), "compute-start record");
        if (status == 0)
            status = report(qs_cuda_launch_ntt_forward_batch(device_left, device_left_ntt,
                                                             matrix_products, nullptr),
                            "batched matrix forward NTT");
        if (status == 0)
            status = report(qs_cuda_launch_ntt_forward_batch(device_right, device_right_ntt,
                                                             matrix_products, nullptr),
                            "batched secret forward NTT");
        if (status == 0)
            status = report(qs_cuda_launch_ntt_multiply_batch(device_left_ntt,
                device_right_ntt, device_product_ntt, matrix_products, nullptr),
                "batched base multiplication");
        if (status == 0)
            status = report(qs_cuda_launch_ntt_inverse_batch(device_product_ntt,
                device_products, matrix_products, nullptr), "batched inverse NTT");
        if (status == 0)
            status = report(qs_cuda_launch_poly_add_batch(device_error, device_products,
                device_accumulator, row_polynomials, nullptr), "error polynomial add");
        for (int col = 1; status == 0 && col < k; ++col) {
            const std::size_t offset = static_cast<std::size_t>(col) * row_polynomials *
                coefficients_per_polynomial;
            status = report(qs_cuda_launch_poly_add_batch(device_accumulator,
                device_products + offset, device_accumulator, row_polynomials, nullptr),
                "matrix row accumulation");
        }
        if (status == 0)
            status = report(cudaEventRecord(workspace.stop), "compute-stop record");
        if (status == 0) status = report(cudaEventSynchronize(workspace.stop), "compute sync");
        if (status == 0 && timing != nullptr) {
            float elapsed_ms = 0.0F;
            status = report(cudaEventElapsedTime(&elapsed_ms, workspace.start, workspace.stop),
                            "compute elapsed-time query");
            timing->device_compute_ms = static_cast<double>(elapsed_ms);
        }
    }
    const auto unpack_start=std::chrono::steady_clock::now();
    if (status == 0) {
        const auto start = std::chrono::steady_clock::now();
        status = report(cudaMemcpy(workspace.compact.get(), device_accumulator, row_bytes,
                                   cudaMemcpyDeviceToHost), "single result download");
        const auto stop = std::chrono::steady_clock::now();
        if (status == 0 && timing != nullptr)
            timing->device_to_host_ms =
                std::chrono::duration<double, std::milli>(stop - start).count();
        if (status == 0) {
            for (std::size_t key = 0; key < key_count; ++key)
                for (int row = 0; row < k; ++row)
                    results[key].value[row] = workspace.compact[key * ks +
                        static_cast<std::size_t>(row)];
            if(timing)timing->unpacking_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-unpack_start).count()-timing->device_to_host_ms;
        }
    }

    if(timing)timing->end_to_end_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-total_start).count();
    return status;
}
