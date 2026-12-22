#include "qs_stage1.h"
#include "ntt_mappings_detail.cuh"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace {

/* ---------------- Mapping (a): One thread per key ---------------- */

__global__ void ntt_forward_per_key_kernel(const int16_t *in, int16_t *out,
                                           std::size_t count, int reduction)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    qs_stage1::ntt_forward_poly_seq(in + idx * 256U, out + idx * 256U, reduction, false);
}

__global__ void ntt_inverse_per_key_kernel(const int16_t *in, int16_t *out,
                                           std::size_t count, int reduction)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    qs_stage1::ntt_inverse_poly_seq(in + idx * 256U, out + idx * 256U, reduction, false);
}

__global__ void matvec_per_key_kernel(const qs_matvec_key_t *keys,
                                      qs_matvec_result_t *results,
                                      std::size_t key_count, int reduction)
{
    const std::size_t key = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (key >= key_count) return;
    qs_stage1::matvec_per_key_seq(keys[key], results[key], reduction);
}

/* ---------------- Mapping (b): One thread per polynomial ---------------- */

__global__ void ntt_forward_per_poly_kernel(const int16_t *in, int16_t *out,
                                            std::size_t count, int reduction,
                                            bool keep_domain)
{
    const std::size_t poly = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (poly >= count) return;
    qs_stage1::ntt_forward_poly_seq(in + poly * 256U, out + poly * 256U, reduction, keep_domain);
}

__global__ void ntt_inverse_per_poly_kernel(const int16_t *in, int16_t *out,
                                            std::size_t count, int reduction,
                                            bool inputs_in_domain)
{
    const std::size_t poly = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (poly >= count) return;
    qs_stage1::ntt_inverse_poly_seq(in + poly * 256U, out + poly * 256U, reduction, inputs_in_domain);
}

__global__ void base_mul_per_poly_kernel(const int16_t *left, const int16_t *right,
                                         int16_t *out, std::size_t count,
                                         int reduction, bool inputs_in_domain)
{
    const std::size_t poly = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (poly >= count) return;
    const std::size_t base = poly * 256U;
    qs_stage1::base_mul_poly_seq(left + base, right + base, out + base,
                                 reduction, inputs_in_domain);
}

__global__ void poly_add_row_per_poly_kernel(const int16_t *error, const int16_t *products,
                                             int16_t *out, std::size_t row_polynomials,
                                             int k, int reduction)
{
    const std::size_t row_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row_idx >= row_polynomials) return;
    const std::size_t base = row_idx * 256U;
    for (int i = 0; i < 256; ++i) {
        int32_t acc = qs_stage1::red_reduce(error[base + i], reduction);
        for (int col = 0; col < k; ++col) {
            const std::size_t p_idx = (static_cast<std::size_t>(col) * row_polynomials + row_idx) * 256U + i;
            acc = qs_stage1::red_reduce(acc + static_cast<int32_t>(products[p_idx]), reduction);
        }
        out[base + i] = static_cast<int16_t>(acc);
    }
}

/* ---------------- Mapping (c): One thread per butterfly (shared memory) ---------------- */

__global__ void ntt_forward_smem_kernel(const int16_t *in, int16_t *out,
                                        std::size_t count, int reduction,
                                        bool keep_domain)
{
    const std::size_t poly = blockIdx.x;
    const int b = static_cast<int>(threadIdx.x);
    if (poly >= count || b >= 128) return;

    __shared__ int16_t s_poly[256];
    const std::size_t base = poly * 256U;
    s_poly[b] = static_cast<int16_t>(qs_stage1::red_to_domain(in[base + b], reduction));
    s_poly[b + 128] = static_cast<int16_t>(qs_stage1::red_to_domain(in[base + b + 128], reduction));
    __syncthreads();

    unsigned int twiddle_base = 1U;
    for (int length = 128; length >= 2; length /= 2) {
        qs_stage1::forward_butterfly(s_poly, b, length, twiddle_base, reduction);
        __syncthreads();
        twiddle_base += static_cast<unsigned int>(256 / (2 * length));
    }

    if (!keep_domain && reduction == QS_RED_MONTGOMERY) {
        out[base + b] = static_cast<int16_t>(qs_stage1::red_from_domain(s_poly[b], reduction));
        out[base + b + 128] = static_cast<int16_t>(qs_stage1::red_from_domain(s_poly[b + 128], reduction));
    } else {
        out[base + b] = s_poly[b];
        out[base + b + 128] = s_poly[b + 128];
    }
}

__global__ void ntt_inverse_smem_kernel(const int16_t *in, int16_t *out,
                                        std::size_t count, int reduction,
                                        bool inputs_in_domain)
{
    const std::size_t poly = blockIdx.x;
    const int b = static_cast<int>(threadIdx.x);
    if (poly >= count || b >= 128) return;

    __shared__ int16_t s_poly[256];
    const std::size_t base = poly * 256U;
    s_poly[b] = inputs_in_domain
        ? in[base + b]
        : static_cast<int16_t>(qs_stage1::red_to_domain(in[base + b], reduction));
    s_poly[b + 128] = inputs_in_domain
        ? in[base + b + 128]
        : static_cast<int16_t>(qs_stage1::red_to_domain(in[base + b + 128], reduction));
    __syncthreads();

    unsigned int twiddle_index = 127U;
    for (int length = 2; length <= 128; length *= 2) {
        qs_stage1::inverse_butterfly(s_poly, b, length, twiddle_index, reduction);
        __syncthreads();
        twiddle_index -= static_cast<unsigned int>(256 / (2 * length));
    }

    const int32_t inv_n = qs_stage1::red_to_domain(3303, reduction);
    const int32_t v0 = qs_stage1::red_mul(s_poly[b], inv_n, reduction);
    const int32_t v1 = qs_stage1::red_mul(s_poly[b + 128], inv_n, reduction);
    out[base + b] = static_cast<int16_t>(qs_stage1::red_from_domain(v0, reduction));
    out[base + b + 128] = static_cast<int16_t>(qs_stage1::red_from_domain(v1, reduction));
}

__global__ void base_mul_smem_kernel(const int16_t *left, const int16_t *right,
                                     int16_t *out, std::size_t count,
                                     int reduction, bool inputs_in_domain)
{
    const std::size_t poly = blockIdx.x;
    const unsigned int comp = threadIdx.x;
    if (poly >= count || comp >= 128U) return;
    const std::size_t base = poly * 256U;
    qs_stage1::base_mul_pair(left + base, right + base, out + base,
                             comp, reduction, inputs_in_domain);
}

__global__ void poly_add_row_coeff_kernel(const int16_t *error, const int16_t *products,
                                          int16_t *out, std::size_t row_polynomials,
                                          int k, int reduction)
{
    const std::size_t row_idx = blockIdx.x;
    const unsigned int coeff = threadIdx.x;
    if (row_idx >= row_polynomials || coeff >= 256U) return;
    const std::size_t base = row_idx * 256U + coeff;
    int32_t acc = qs_stage1::red_reduce(error[base], reduction);
    for (int col = 0; col < k; ++col) {
        const std::size_t p_idx = (static_cast<std::size_t>(col) * row_polynomials + row_idx) * 256U + coeff;
        acc = qs_stage1::red_reduce(acc + static_cast<int32_t>(products[p_idx]), reduction);
    }
    out[base] = static_cast<int16_t>(acc);
}

/* ---------------- Reusable Workspace for Matvec ---------------- */

struct Stage1Workspace {
    std::unique_ptr<qs_poly_t[]> packed, compact;
    std::size_t packed_capacity = 0, compact_capacity = 0;
    int16_t *upload = nullptr, *left_ntt = nullptr, *right_ntt = nullptr;
    int16_t *product_ntt = nullptr, *products = nullptr, *acc = nullptr;
    std::size_t upload_cap = 0, left_cap = 0, right_cap = 0;
    std::size_t prod_ntt_cap = 0, prods_cap = 0, row_cap = 0;
    qs_matvec_key_t *d_keys = nullptr;
    qs_matvec_result_t *d_results = nullptr;
    std::size_t key_cap = 0, res_cap = 0;
    cudaEvent_t start = nullptr, stop = nullptr;
};

Stage1Workspace g_ws;

int check_cuda(cudaError_t err, const char *what)
{
    if (err == cudaSuccess) return 0;
    std::fprintf(stderr, "Stage1 CUDA error (%s): %s\n", what, cudaGetErrorString(err));
    return -1;
}

int ensure_buf(void **ptr, std::size_t *cap, std::size_t bytes)
{
    if (*ptr && *cap >= bytes) return 0;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    if (check_cuda(cudaMalloc(ptr, bytes), "cudaMalloc") != 0) return -1;
    *cap = bytes;
    return 0;
}

int launch_transform(const qs_poly_t *input, qs_poly_t *output,
                     size_t batch_count, qs_mapping_mode_t mapping,
                     qs_reduction_mode_t reduction, bool inverse)
{
    if (batch_count == 0U) return 0;
    if (input == nullptr || output == nullptr) return -1;
    const std::size_t bytes = batch_count * sizeof(qs_poly_t);
    int16_t *d_in = nullptr, *d_out = nullptr;
    if (cudaMalloc(&d_in, bytes) != cudaSuccess ||
        cudaMalloc(&d_out, bytes) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        return -1;
    }
    int status = 0;
    if (cudaMemcpy(d_in, input, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        status = -1;
        goto cleanup;
    }
    if (mapping == QS_MAP_PER_KEY) {
        const unsigned int threads = 128U;
        const unsigned int blocks = static_cast<unsigned int>((batch_count + threads - 1U) / threads);
        if (inverse) {
            ntt_inverse_per_key_kernel<<<blocks, threads>>>(d_in, d_out, batch_count, reduction);
        } else {
            ntt_forward_per_key_kernel<<<blocks, threads>>>(d_in, d_out, batch_count, reduction);
        }
    } else if (mapping == QS_MAP_PER_POLY) {
        const unsigned int threads = 128U;
        const unsigned int blocks = static_cast<unsigned int>((batch_count + threads - 1U) / threads);
        if (inverse) {
            ntt_inverse_per_poly_kernel<<<blocks, threads>>>(d_in, d_out, batch_count, reduction, false);
        } else {
            ntt_forward_per_poly_kernel<<<blocks, threads>>>(d_in, d_out, batch_count, reduction, false);
        }
    } else if (mapping == QS_MAP_PER_BUTTERFLY_SMEM) {
        const dim3 grid(static_cast<unsigned int>(batch_count), 1U, 1U);
        if (inverse) {
            ntt_inverse_smem_kernel<<<grid, 128>>>(d_in, d_out, batch_count, reduction, false);
        } else {
            ntt_forward_smem_kernel<<<grid, 128>>>(d_in, d_out, batch_count, reduction, false);
        }
    } else {
        status = -1;
        goto cleanup;
    }
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(output, d_out, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        status = -1;
    }
cleanup:
    cudaFree(d_in);
    cudaFree(d_out);
    return status;
}

} // namespace

extern "C" int qs_cuda_ntt_forward_mapping(const qs_poly_t *input, qs_poly_t *output,
                                           size_t batch_count, qs_mapping_mode_t mapping,
                                           qs_reduction_mode_t reduction)
{
    return launch_transform(input, output, batch_count, mapping, reduction, false);
}

extern "C" int qs_cuda_ntt_inverse_mapping(const qs_poly_t *input, qs_poly_t *output,
                                           size_t batch_count, qs_mapping_mode_t mapping,
                                           qs_reduction_mode_t reduction)
{
    return launch_transform(input, output, batch_count, mapping, reduction, true);
}

extern "C" int qs_cuda_matvec_mapping(const qs_matvec_key_t *keys, size_t key_count,
                                      qs_matvec_result_t *results,
                                      qs_mapping_mode_t mapping,
                                      qs_reduction_mode_t reduction,
                                      qs_stage1_timing_t *timing)
{
    if (timing) *timing = qs_stage1_timing_t{};
    const auto total_start = std::chrono::steady_clock::now();
    if (key_count == 0U) return 0;
    if (keys == nullptr || results == nullptr) return -1;
    const int k = keys[0].k;
    if (k < 2 || k > QS_MATVEC_MAX_K) return -1;
    for (std::size_t i = 0; i < key_count; ++i) {
        if (keys[i].k != k) return -1;
    }

    if (g_ws.start == nullptr && cudaEventCreate(&g_ws.start) != cudaSuccess) return -1;
    if (g_ws.stop == nullptr && cudaEventCreate(&g_ws.stop) != cudaSuccess) return -1;

    if (mapping == QS_MAP_PER_KEY) {
        const std::size_t kbytes = key_count * sizeof(qs_matvec_key_t);
        const std::size_t rbytes = key_count * sizeof(qs_matvec_result_t);
        if (ensure_buf(reinterpret_cast<void **>(&g_ws.d_keys), &g_ws.key_cap, kbytes) != 0 ||
            ensure_buf(reinterpret_cast<void **>(&g_ws.d_results), &g_ws.res_cap, rbytes) != 0) {
            return -1;
        }

        const auto h2d_start = std::chrono::steady_clock::now();
        if (check_cuda(cudaMemcpy(g_ws.d_keys, keys, kbytes, cudaMemcpyHostToDevice), "per_key H2D") != 0) return -1;
        const auto h2d_stop = std::chrono::steady_clock::now();

        const unsigned int threads = 64U;
        const unsigned int blocks = static_cast<unsigned int>((key_count + threads - 1U) / threads);
        if (check_cuda(cudaEventRecord(g_ws.start), "per_key eventRecord start") != 0) return -1;
        matvec_per_key_kernel<<<blocks, threads>>>(g_ws.d_keys, g_ws.d_results, key_count, reduction);
        if (check_cuda(cudaGetLastError(), "per_key launch") != 0 ||
            check_cuda(cudaEventRecord(g_ws.stop), "per_key eventRecord stop") != 0 ||
            check_cuda(cudaEventSynchronize(g_ws.stop), "per_key sync") != 0) {
            return -1;
        }
        float compute_ms = 0.0F;
        if (check_cuda(cudaEventElapsedTime(&compute_ms, g_ws.start, g_ws.stop), "per_key elapsed") != 0) return -1;

        const auto d2h_start = std::chrono::steady_clock::now();
        if (check_cuda(cudaMemcpy(results, g_ws.d_results, rbytes, cudaMemcpyDeviceToHost), "per_key D2H") != 0) return -1;
        const auto d2h_stop = std::chrono::steady_clock::now();

        if (timing) {
            timing->transfer_ms =
                std::chrono::duration<double, std::milli>(h2d_stop - h2d_start).count() +
                std::chrono::duration<double, std::milli>(d2h_stop - d2h_start).count();
            timing->compute_ms = static_cast<double>(compute_ms);
            timing->end_to_end_ms =
                std::chrono::duration<double, std::milli>(d2h_stop - total_start).count();
        }
        return 0;
    }

    const std::size_t ks = static_cast<std::size_t>(k);
    const std::size_t row_polys = key_count * ks;
    const std::size_t mat_prods = row_polys * ks;
    const std::size_t packed_polys = 2U * mat_prods + row_polys;
    const std::size_t prod_bytes = mat_prods * sizeof(qs_poly_t);
    const std::size_t row_bytes = row_polys * sizeof(qs_poly_t);
    const std::size_t upload_bytes = packed_polys * sizeof(qs_poly_t);

    if (g_ws.packed_capacity < packed_polys) {
        std::unique_ptr<qs_poly_t[]> next(new (std::nothrow) qs_poly_t[packed_polys]);
        if (!next) return -1;
        g_ws.packed = std::move(next);
        g_ws.packed_capacity = packed_polys;
    }
    if (g_ws.compact_capacity < row_polys) {
        std::unique_ptr<qs_poly_t[]> next(new (std::nothrow) qs_poly_t[row_polys]);
        if (!next) return -1;
        g_ws.compact = std::move(next);
        g_ws.compact_capacity = row_polys;
    }

    qs_poly_t *left = g_ws.packed.get();
    qs_poly_t *right = left + mat_prods;
    qs_poly_t *error = right + mat_prods;
    for (int col = 0; col < k; ++col) {
        for (std::size_t key = 0; key < key_count; ++key) {
            for (int row = 0; row < k; ++row) {
                const std::size_t idx = static_cast<std::size_t>(col) * row_polys +
                                        key * ks + static_cast<std::size_t>(row);
                left[idx] = keys[key].matrix[row][col];
                right[idx] = keys[key].secret[col];
            }
        }
    }
    for (std::size_t key = 0; key < key_count; ++key) {
        for (int row = 0; row < k; ++row) {
            error[key * ks + static_cast<std::size_t>(row)] = keys[key].error[row];
        }
    }

    if (ensure_buf(reinterpret_cast<void **>(&g_ws.upload), &g_ws.upload_cap, upload_bytes) != 0 ||
        ensure_buf(reinterpret_cast<void **>(&g_ws.left_ntt), &g_ws.left_cap, prod_bytes) != 0 ||
        ensure_buf(reinterpret_cast<void **>(&g_ws.right_ntt), &g_ws.right_cap, prod_bytes) != 0 ||
        ensure_buf(reinterpret_cast<void **>(&g_ws.product_ntt), &g_ws.prod_ntt_cap, prod_bytes) != 0 ||
        ensure_buf(reinterpret_cast<void **>(&g_ws.products), &g_ws.prods_cap, prod_bytes) != 0 ||
        ensure_buf(reinterpret_cast<void **>(&g_ws.acc), &g_ws.row_cap, row_bytes) != 0) {
        return -1;
    }

    const auto h2d_start = std::chrono::steady_clock::now();
    if (check_cuda(cudaMemcpy(g_ws.upload, g_ws.packed.get(), upload_bytes, cudaMemcpyHostToDevice), "matvec H2D") != 0) {
        return -1;
    }
    const auto h2d_stop = std::chrono::steady_clock::now();

    const int16_t *d_left = g_ws.upload;
    const int16_t *d_right = g_ws.upload + mat_prods * 256U;
    const int16_t *d_error = g_ws.upload + 2U * mat_prods * 256U;

    if (cudaEventRecord(g_ws.start) != cudaSuccess) return -1;
    if (mapping == QS_MAP_PER_POLY) {
        const unsigned int threads = 128U;
        const unsigned int prod_blocks = static_cast<unsigned int>((mat_prods + threads - 1U) / threads);
        const unsigned int row_blocks = static_cast<unsigned int>((row_polys + threads - 1U) / threads);
        ntt_forward_per_poly_kernel<<<prod_blocks, threads>>>(d_left, g_ws.left_ntt, mat_prods, reduction, true);
        ntt_forward_per_poly_kernel<<<prod_blocks, threads>>>(d_right, g_ws.right_ntt, mat_prods, reduction, true);
        base_mul_per_poly_kernel<<<prod_blocks, threads>>>(g_ws.left_ntt, g_ws.right_ntt,
                                                           g_ws.product_ntt, mat_prods, reduction, true);
        ntt_inverse_per_poly_kernel<<<prod_blocks, threads>>>(g_ws.product_ntt, g_ws.products, mat_prods, reduction, true);
        poly_add_row_per_poly_kernel<<<row_blocks, threads>>>(d_error, g_ws.products,
                                                              g_ws.acc, row_polys, k, reduction);
    } else if (mapping == QS_MAP_PER_BUTTERFLY_SMEM) {
        const dim3 prod_grid(static_cast<unsigned int>(mat_prods), 1U, 1U);
        const dim3 row_grid(static_cast<unsigned int>(row_polys), 1U, 1U);
        ntt_forward_smem_kernel<<<prod_grid, 128>>>(d_left, g_ws.left_ntt, mat_prods, reduction, true);
        ntt_forward_smem_kernel<<<prod_grid, 128>>>(d_right, g_ws.right_ntt, mat_prods, reduction, true);
        base_mul_smem_kernel<<<prod_grid, 128>>>(g_ws.left_ntt, g_ws.right_ntt,
                                                 g_ws.product_ntt, mat_prods, reduction, true);
        ntt_inverse_smem_kernel<<<prod_grid, 128>>>(g_ws.product_ntt, g_ws.products, mat_prods, reduction, true);
        poly_add_row_coeff_kernel<<<row_grid, 256>>>(d_error, g_ws.products,
                                                     g_ws.acc, row_polys, k, reduction);
    } else {
        return -1;
    }

    if (check_cuda(cudaGetLastError(), "matvec kernel launch") != 0 ||
        check_cuda(cudaEventRecord(g_ws.stop), "matvec eventRecord stop") != 0 ||
        check_cuda(cudaEventSynchronize(g_ws.stop), "matvec sync") != 0) {
        return -1;
    }
    float compute_ms = 0.0F;
    if (check_cuda(cudaEventElapsedTime(&compute_ms, g_ws.start, g_ws.stop), "matvec elapsed") != 0) return -1;

    const auto d2h_start = std::chrono::steady_clock::now();
    if (check_cuda(cudaMemcpy(g_ws.compact.get(), g_ws.acc, row_bytes, cudaMemcpyDeviceToHost), "matvec D2H") != 0) {
        return -1;
    }
    const auto d2h_stop = std::chrono::steady_clock::now();

    for (std::size_t key = 0; key < key_count; ++key) {
        for (int row = 0; row < k; ++row) {
            results[key].value[row] = g_ws.compact[key * ks + static_cast<std::size_t>(row)];
        }
    }

    if (timing) {
        timing->transfer_ms =
            std::chrono::duration<double, std::milli>(h2d_stop - h2d_start).count() +
            std::chrono::duration<double, std::milli>(d2h_stop - d2h_start).count();
        timing->compute_ms = static_cast<double>(compute_ms);
        timing->end_to_end_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - total_start).count();
    }
    return 0;
}
