#include "qs_cuda.h"

#include "kernels/qs_cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <limits>
#include <new>
#include <vector>

namespace {

constexpr std::size_t coefficients_per_polynomial = 256U;
constexpr std::size_t bytes_per_polynomial = sizeof(qs_poly_t);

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
    std::vector<qs_poly_t> packed;
    try {
        packed.resize(packed_polynomials);
    } catch (const std::bad_alloc &) {
        return -1;
    }
    qs_poly_t *left = packed.data();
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

    int16_t *device_upload = nullptr;
    int16_t *device_left_ntt = nullptr;
    int16_t *device_right_ntt = nullptr;
    int16_t *device_product_ntt = nullptr;
    int16_t *device_products = nullptr;
    int16_t *device_accumulator = nullptr;
    cudaEvent_t compute_start = nullptr, compute_stop = nullptr;
    int status = 0;
    auto allocate = [&status](void **ptr, std::size_t bytes) {
        if (status == 0) status = report(cudaMalloc(ptr, bytes), "allocation");
    };
    allocate(reinterpret_cast<void **>(&device_upload), upload_bytes);
    allocate(reinterpret_cast<void **>(&device_left_ntt), product_bytes);
    allocate(reinterpret_cast<void **>(&device_right_ntt), product_bytes);
    allocate(reinterpret_cast<void **>(&device_product_ntt), product_bytes);
    allocate(reinterpret_cast<void **>(&device_products), product_bytes);
    allocate(reinterpret_cast<void **>(&device_accumulator), row_bytes);
    if (status == 0)
        status = report(cudaEventCreate(&compute_start), "compute-start event creation");
    if (status == 0)
        status = report(cudaEventCreate(&compute_stop), "compute-stop event creation");

    if (status == 0) {
        const auto start = std::chrono::steady_clock::now();
        status = report(cudaMemcpy(device_upload, packed.data(), upload_bytes,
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
        status = report(cudaEventRecord(compute_start), "compute-start record");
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
            status = report(cudaEventRecord(compute_stop), "compute-stop record");
        if (status == 0) status = report(cudaEventSynchronize(compute_stop), "compute sync");
        if (status == 0 && timing != nullptr) {
            float elapsed_ms = 0.0F;
            status = report(cudaEventElapsedTime(&elapsed_ms, compute_start, compute_stop),
                            "compute elapsed-time query");
            timing->device_compute_ms = static_cast<double>(elapsed_ms);
        }
    }
    std::vector<qs_poly_t> compact_results;
    try {
        compact_results.resize(row_polynomials);
    } catch (const std::bad_alloc &) {
        status = -1;
    }
    if (status == 0) {
        const auto start = std::chrono::steady_clock::now();
        status = report(cudaMemcpy(compact_results.data(), device_accumulator, row_bytes,
                                   cudaMemcpyDeviceToHost), "single result download");
        const auto stop = std::chrono::steady_clock::now();
        if (status == 0 && timing != nullptr)
            timing->device_to_host_ms =
                std::chrono::duration<double, std::milli>(stop - start).count();
        if (status == 0) {
            for (std::size_t key = 0; key < key_count; ++key)
                for (int row = 0; row < k; ++row)
                    results[key].value[row] = compact_results[key * ks +
                        static_cast<std::size_t>(row)];
        }
    }

    if (compute_start != nullptr) (void)cudaEventDestroy(compute_start);
    if (compute_stop != nullptr) (void)cudaEventDestroy(compute_stop);
    if (device_accumulator != nullptr) (void)cudaFree(device_accumulator);
    if (device_products != nullptr) (void)cudaFree(device_products);
    if (device_product_ntt != nullptr) (void)cudaFree(device_product_ntt);
    if (device_right_ntt != nullptr) (void)cudaFree(device_right_ntt);
    if (device_left_ntt != nullptr) (void)cudaFree(device_left_ntt);
    if (device_upload != nullptr) (void)cudaFree(device_upload);
    return status;
}
