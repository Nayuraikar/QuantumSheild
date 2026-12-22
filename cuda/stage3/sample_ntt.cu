#include "qs_stage3.h"
#include "sample_ntt.cuh"
#include "../stage1/ntt_mappings_detail.cuh"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <memory>
#include <new>

namespace {

__global__ void sample_matrix_a_kernel(const uint8_t *rhos, std::size_t key_count,
                                       int k, int16_t *out_matrices)
{
    const std::size_t entry = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t kk = static_cast<std::size_t>(k) * static_cast<std::size_t>(k);
    const std::size_t total = key_count * kk;
    if (entry >= total) return;

    const std::size_t key = entry / kk;
    const std::size_t rem = entry % kk;
    const int row = static_cast<int>(rem / static_cast<std::size_t>(k));
    const int col = static_cast<int>(rem % static_cast<std::size_t>(k));

    uint8_t seed[34];
    const uint8_t *rho = rhos + key * 32U;
    for (int i = 0; i < 32; ++i) seed[i] = rho[i];
    seed[32] = static_cast<uint8_t>(col); /* j */
    seed[33] = static_cast<uint8_t>(row); /* i */

    qs_stage3::sample_ntt_34(seed, out_matrices + entry * 256U);
}

__global__ void s3_ntt_forward_poly_kernel(const int16_t *in, int16_t *out,
                                           std::size_t count, int reduction, bool keep_domain)
{
    const std::size_t poly = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (poly >= count) return;
    qs_stage1::ntt_forward_poly_seq(in + poly * 256U, out + poly * 256U, reduction, keep_domain);
}

__global__ void s3_ntt_forward_smem_kernel(const int16_t *in, int16_t *out,
                                           std::size_t count, int reduction, bool keep_domain)
{
    const std::size_t poly = blockIdx.x;
    const int b = static_cast<int>(threadIdx.x);
    if (poly >= count || b >= 128) return;

    __shared__ int16_t s_poly[256];
    const std::size_t base = poly * 256U;
    s_poly[b] = static_cast<int16_t>(qs_stage1::red_to_domain(in[base + b], reduction));
    s_poly[b + 128] = static_cast<int16_t>(qs_stage1::red_to_domain(in[base + b + 128], reduction));
    __syncthreads();

    unsigned int tb = 1U;
    for (int len = 128; len >= 2; len /= 2) {
        qs_stage1::forward_butterfly(s_poly, b, len, tb, reduction);
        __syncthreads();
        tb += static_cast<unsigned int>(256 / (2 * len));
    }
    if (!keep_domain && reduction == QS_RED_MONTGOMERY) {
        out[base + b] = static_cast<int16_t>(qs_stage1::red_from_domain(s_poly[b], reduction));
        out[base + b + 128] = static_cast<int16_t>(qs_stage1::red_from_domain(s_poly[b + 128], reduction));
    } else {
        out[base + b] = s_poly[b];
        out[base + b + 128] = s_poly[b + 128];
    }
}

/* Compute t = e_ntt + sum_col (A[row][col] o s_ntt[col]) in NTT domain, per (key, row) polynomial. */
__global__ void ntt_domain_matvec_per_poly_kernel(const int16_t *a_ntt,
                                                  const int16_t *s_ntt,
                                                  const int16_t *e_ntt,
                                                  int16_t *out,
                                                  std::size_t key_count, int k,
                                                  int reduction, bool s_e_in_domain)
{
    const std::size_t row_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total_rows = key_count * static_cast<std::size_t>(k);
    if (row_idx >= total_rows) return;

    const std::size_t key = row_idx / static_cast<std::size_t>(k);
    const int row = static_cast<int>(row_idx % static_cast<std::size_t>(k));
    const std::size_t out_base = row_idx * 256U;

    for (unsigned int comp = 0U; comp < 128U; ++comp) {
        const unsigned int c0_off = 2U * comp;
        const unsigned int c1_off = c0_off + 1U;
        const int32_t gamma = qs_stage1::modular_power_domain(
            17, 2U * qs_stage1::bit_reverse_7(comp) + 1U, reduction);

        int32_t acc0 = qs_stage1::red_from_domain(
            s_e_in_domain ? static_cast<int32_t>(e_ntt[out_base + c0_off])
                          : qs_stage1::red_to_domain(e_ntt[out_base + c0_off], reduction),
            reduction);
        int32_t acc1 = qs_stage1::red_from_domain(
            s_e_in_domain ? static_cast<int32_t>(e_ntt[out_base + c1_off])
                          : qs_stage1::red_to_domain(e_ntt[out_base + c1_off], reduction),
            reduction);

        for (int col = 0; col < k; ++col) {
            const std::size_t a_base = (key * static_cast<std::size_t>(k * k) +
                                        static_cast<std::size_t>(row * k + col)) * 256U;
            const std::size_t s_base = (key * static_cast<std::size_t>(k) +
                                        static_cast<std::size_t>(col)) * 256U;
            /* A is always canonical [0, 3328] from SampleNTT */
            const int32_t a0 = qs_stage1::red_to_domain(a_ntt[a_base + c0_off], reduction);
            const int32_t a1 = qs_stage1::red_to_domain(a_ntt[a_base + c1_off], reduction);
            const int32_t b0 = s_e_in_domain ? static_cast<int32_t>(s_ntt[s_base + c0_off])
                                             : qs_stage1::red_to_domain(s_ntt[s_base + c0_off], reduction);
            const int32_t b1 = s_e_in_domain ? static_cast<int32_t>(s_ntt[s_base + c1_off])
                                             : qs_stage1::red_to_domain(s_ntt[s_base + c1_off], reduction);
            const int32_t p0 = qs_stage1::red_add(
                qs_stage1::red_mul(a0, b0, reduction),
                qs_stage1::red_mul(qs_stage1::red_mul(a1, b1, reduction), gamma, reduction),
                reduction);
            const int32_t p1 = qs_stage1::red_add(
                qs_stage1::red_mul(a0, b1, reduction),
                qs_stage1::red_mul(a1, b0, reduction),
                reduction);
            acc0 = qs_stage2::mod_q_add(acc0, qs_stage1::red_from_domain(p0, reduction));
            acc1 = qs_stage2::mod_q_add(acc1, qs_stage1::red_from_domain(p1, reduction));
        }
        out[out_base + c0_off] = static_cast<int16_t>(acc0);
        out[out_base + c1_off] = static_cast<int16_t>(acc1);
    }
}

__global__ void ntt_domain_matvec_butterfly_kernel(const int16_t *a_ntt,
                                                   const int16_t *s_ntt,
                                                   const int16_t *e_ntt,
                                                   int16_t *out,
                                                   std::size_t key_count, int k,
                                                   int reduction, bool s_e_in_domain)
{
    const std::size_t row_idx = blockIdx.x;
    const unsigned int comp = threadIdx.x;
    const std::size_t total_rows = key_count * static_cast<std::size_t>(k);
    if (row_idx >= total_rows || comp >= 128U) return;

    const std::size_t key = row_idx / static_cast<std::size_t>(k);
    const int row = static_cast<int>(row_idx % static_cast<std::size_t>(k));
    const std::size_t out_base = row_idx * 256U;
    const unsigned int c0_off = 2U * comp;
    const unsigned int c1_off = c0_off + 1U;
    const int32_t gamma = qs_stage1::modular_power_domain(
        17, 2U * qs_stage1::bit_reverse_7(comp) + 1U, reduction);

    int32_t acc0 = qs_stage1::red_from_domain(
        s_e_in_domain ? static_cast<int32_t>(e_ntt[out_base + c0_off])
                      : qs_stage1::red_to_domain(e_ntt[out_base + c0_off], reduction),
        reduction);
    int32_t acc1 = qs_stage1::red_from_domain(
        s_e_in_domain ? static_cast<int32_t>(e_ntt[out_base + c1_off])
                      : qs_stage1::red_to_domain(e_ntt[out_base + c1_off], reduction),
        reduction);

    for (int col = 0; col < k; ++col) {
        const std::size_t a_base = (key * static_cast<std::size_t>(k * k) +
                                    static_cast<std::size_t>(row * k + col)) * 256U;
        const std::size_t s_base = (key * static_cast<std::size_t>(k) +
                                    static_cast<std::size_t>(col)) * 256U;
        const int32_t a0 = qs_stage1::red_to_domain(a_ntt[a_base + c0_off], reduction);
        const int32_t a1 = qs_stage1::red_to_domain(a_ntt[a_base + c1_off], reduction);
        const int32_t b0 = s_e_in_domain ? static_cast<int32_t>(s_ntt[s_base + c0_off])
                                         : qs_stage1::red_to_domain(s_ntt[s_base + c0_off], reduction);
        const int32_t b1 = s_e_in_domain ? static_cast<int32_t>(s_ntt[s_base + c1_off])
                                         : qs_stage1::red_to_domain(s_ntt[s_base + c1_off], reduction);
        const int32_t p0 = qs_stage1::red_add(
            qs_stage1::red_mul(a0, b0, reduction),
            qs_stage1::red_mul(qs_stage1::red_mul(a1, b1, reduction), gamma, reduction),
            reduction);
        const int32_t p1 = qs_stage1::red_add(
            qs_stage1::red_mul(a0, b1, reduction),
            qs_stage1::red_mul(a1, b0, reduction),
            reduction);
        acc0 = qs_stage2::mod_q_add(acc0, qs_stage1::red_from_domain(p0, reduction));
        acc1 = qs_stage2::mod_q_add(acc1, qs_stage1::red_from_domain(p1, reduction));
    }
    out[out_base + c0_off] = static_cast<int16_t>(acc0);
    out[out_base + c1_off] = static_cast<int16_t>(acc1);
}

__global__ void ntt_domain_matvec_per_key_kernel(const int16_t *a_ntt,
                                                 const int16_t *s_in,
                                                 const int16_t *e_in,
                                                 int16_t *out,
                                                 std::size_t key_count, int k,
                                                 int reduction)
{
    const std::size_t key = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (key >= key_count) return;

    int16_t s_ntt[QS_MATVEC_MAX_K][256];
    int16_t e_ntt[256];
    int16_t prod_ntt[256];

    for (int col = 0; col < k; ++col) {
        const std::size_t s_base = (key * static_cast<std::size_t>(k) + static_cast<std::size_t>(col)) * 256U;
        qs_stage1::ntt_forward_poly_seq(s_in + s_base, s_ntt[col], reduction, true);
    }
    for (int row = 0; row < k; ++row) {
        const std::size_t row_base = (key * static_cast<std::size_t>(k) + static_cast<std::size_t>(row)) * 256U;
        qs_stage1::ntt_forward_poly_seq(e_in + row_base, e_ntt, reduction, false);
        for (int i = 0; i < 256; ++i) {
            out[row_base + i] = e_ntt[i];
        }
        for (int col = 0; col < k; ++col) {
            const std::size_t a_base = (key * static_cast<std::size_t>(k * k) +
                                        static_cast<std::size_t>(row * k + col)) * 256U;
            /* A is already in NTT domain (canonical [0, 3328]); convert to domain only if Montgomery. */
            int16_t a_dom[256];
            for (int i = 0; i < 256; ++i) {
                a_dom[i] = static_cast<int16_t>(qs_stage1::red_to_domain(a_ntt[a_base + i], reduction));
            }
            qs_stage1::base_mul_poly_seq(a_dom, s_ntt[col], prod_ntt, reduction, true);
            for (int i = 0; i < 256; ++i) {
                const int32_t p = qs_stage1::red_from_domain(prod_ntt[i], reduction);
                out[row_base + i] = static_cast<int16_t>(qs_stage2::mod_q_add(out[row_base + i], p));
            }
        }
    }
}

struct Stage3Workspace {
    uint8_t *d_rhos = nullptr;
    int16_t *d_a = nullptr, *d_s = nullptr, *d_e = nullptr;
    int16_t *d_s_ntt = nullptr, *d_e_ntt = nullptr, *d_out = nullptr;
    std::size_t rho_cap = 0, a_cap = 0;
    std::size_t s_cap = 0, e_cap = 0, s_ntt_cap = 0, e_ntt_cap = 0, out_cap = 0;
    std::unique_ptr<uint8_t[]> h_rhos;
    std::unique_ptr<qs_poly_t[]> h_s, h_e, h_out;
    std::size_t h_key_cap = 0, h_row_cap = 0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
};

Stage3Workspace g_s3ws;

int check_s3_cuda(cudaError_t err, const char *what)
{
    if (err == cudaSuccess) return 0;
    std::fprintf(stderr, "Stage3 CUDA error (%s): %s\n", what, cudaGetErrorString(err));
    return -1;
}

int ensure_s3_buf(void **ptr, std::size_t *cap, std::size_t bytes)
{
    if (*ptr && *cap >= bytes) return 0;
    if (*ptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    if (check_s3_cuda(cudaMalloc(ptr, bytes), "cudaMalloc") != 0) return -1;
    *cap = bytes;
    return 0;
}

} // namespace

extern "C" int qs_cuda_sample_matrix_a(const uint8_t *rhos, size_t key_count, int k,
                                       qs_poly_t *out_matrices)
{
    if (key_count == 0U) return 0;
    if (rhos == nullptr || out_matrices == nullptr || k < 2 || k > QS_MATVEC_MAX_K) return -1;

    const std::size_t rho_bytes = key_count * 32U;
    const std::size_t mat_polys = key_count * static_cast<std::size_t>(k * k);
    const std::size_t mat_bytes = mat_polys * sizeof(qs_poly_t);

    uint8_t *d_rhos = nullptr;
    int16_t *d_mats = nullptr;
    int status = 0;
    if (cudaMalloc(&d_rhos, rho_bytes) != cudaSuccess ||
        cudaMalloc(&d_mats, mat_bytes) != cudaSuccess) {
        status = -1;
        goto cleanup;
    }
    if (cudaMemcpy(d_rhos, rhos, rho_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        status = -1;
        goto cleanup;
    }
    {
        const unsigned int threads = 64U;
        const unsigned int blocks = static_cast<unsigned int>((mat_polys + threads - 1U) / threads);
        sample_matrix_a_kernel<<<blocks, threads>>>(d_rhos, key_count, k, d_mats);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            status = -1;
            goto cleanup;
        }
    }
    if (cudaMemcpy(out_matrices, d_mats, mat_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        status = -1;
    }

cleanup:
    if (d_rhos) cudaFree(d_rhos);
    if (d_mats) cudaFree(d_mats);
    return status;
}

extern "C" int qs_cuda_matvec_ntt_domain(const qs_matvec_ntt_domain_key_t *keys,
                                         size_t key_count, qs_matvec_result_t *results,
                                         qs_mapping_mode_t mapping,
                                         qs_reduction_mode_t reduction,
                                         qs_stage3_timing_t *timing)
{
    if (timing) *timing = qs_stage3_timing_t{};
    const auto total_start = std::chrono::steady_clock::now();
    if (key_count == 0U) return 0;
    if (keys == nullptr || results == nullptr) return -1;
    const int k = keys[0].k;
    if (k < 2 || k > QS_MATVEC_MAX_K) return -1;
    for (std::size_t i = 0; i < key_count; ++i) {
        if (keys[i].k != k) return -1;
    }

    const std::size_t ks = static_cast<std::size_t>(k);
    const std::size_t row_polys = key_count * ks;
    const std::size_t mat_polys = row_polys * ks;
    const std::size_t rho_bytes = key_count * 32U;
    const std::size_t a_bytes = mat_polys * sizeof(qs_poly_t);
    const std::size_t se_bytes = row_polys * sizeof(qs_poly_t);

    if (g_s3ws.h_key_cap < key_count) {
        g_s3ws.h_rhos.reset(new (std::nothrow) uint8_t[rho_bytes]);
        if (!g_s3ws.h_rhos) return -1;
        g_s3ws.h_key_cap = key_count;
    }
    if (g_s3ws.h_row_cap < row_polys) {
        g_s3ws.h_s.reset(new (std::nothrow) qs_poly_t[row_polys]);
        g_s3ws.h_e.reset(new (std::nothrow) qs_poly_t[row_polys]);
        g_s3ws.h_out.reset(new (std::nothrow) qs_poly_t[row_polys]);
        if (!g_s3ws.h_s || !g_s3ws.h_e || !g_s3ws.h_out) return -1;
        g_s3ws.h_row_cap = row_polys;
    }

    for (std::size_t key = 0; key < key_count; ++key) {
        for (int b = 0; b < 32; ++b) g_s3ws.h_rhos[key * 32U + b] = keys[key].rho[b];
        for (int r = 0; r < k; ++r) {
            g_s3ws.h_s[key * ks + static_cast<std::size_t>(r)] = keys[key].secret[r];
            g_s3ws.h_e[key * ks + static_cast<std::size_t>(r)] = keys[key].error[r];
        }
    }

    if (ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_rhos), &g_s3ws.rho_cap, rho_bytes) != 0 ||
        ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_a), &g_s3ws.a_cap, a_bytes) != 0 ||
        ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_s), &g_s3ws.s_cap, se_bytes) != 0 ||
        ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_e), &g_s3ws.e_cap, se_bytes) != 0 ||
        ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_s_ntt), &g_s3ws.s_ntt_cap, se_bytes) != 0 ||
        ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_e_ntt), &g_s3ws.e_ntt_cap, se_bytes) != 0 ||
        ensure_s3_buf(reinterpret_cast<void **>(&g_s3ws.d_out), &g_s3ws.out_cap, se_bytes) != 0) {
        return -1;
    }

    if ((!g_s3ws.ev0 && cudaEventCreate(&g_s3ws.ev0) != cudaSuccess) ||
        (!g_s3ws.ev1 && cudaEventCreate(&g_s3ws.ev1) != cudaSuccess) ||
        (!g_s3ws.ev2 && cudaEventCreate(&g_s3ws.ev2) != cudaSuccess)) {
        return -1;
    }

    const auto h2d_start = std::chrono::steady_clock::now();
    if (cudaMemcpy(g_s3ws.d_rhos, g_s3ws.h_rhos.get(), rho_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_s3ws.d_s, g_s3ws.h_s.get(), se_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_s3ws.d_e, g_s3ws.h_e.get(), se_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -1;
    }
    const auto h2d_stop = std::chrono::steady_clock::now();

    /* Phase 1: Generate A in NTT domain via SampleNTT (never apply forward NTT to A). */
    const unsigned int samp_threads = 64U;
    const unsigned int samp_blocks = static_cast<unsigned int>((mat_polys + samp_threads - 1U) / samp_threads);
    if (cudaEventRecord(g_s3ws.ev0) != cudaSuccess) return -1;
    sample_matrix_a_kernel<<<samp_blocks, samp_threads>>>(g_s3ws.d_rhos, key_count, k, g_s3ws.d_a);
    if (cudaEventRecord(g_s3ws.ev1) != cudaSuccess) return -1;

    /* Phase 2: NTT(s), NTT(e), t = A o s + e in NTT domain. */
    if (mapping == QS_MAP_PER_KEY) {
        const unsigned int t = 64U;
        const unsigned int b = static_cast<unsigned int>((key_count + t - 1U) / t);
        ntt_domain_matvec_per_key_kernel<<<b, t>>>(g_s3ws.d_a, g_s3ws.d_s, g_s3ws.d_e,
                                                   g_s3ws.d_out, key_count, k, reduction);
    } else if (mapping == QS_MAP_PER_POLY) {
        const unsigned int t = 128U;
        const unsigned int b = static_cast<unsigned int>((row_polys + t - 1U) / t);
        s3_ntt_forward_poly_kernel<<<b, t>>>(g_s3ws.d_s, g_s3ws.d_s_ntt, row_polys, reduction, true);
        s3_ntt_forward_poly_kernel<<<b, t>>>(g_s3ws.d_e, g_s3ws.d_e_ntt, row_polys, reduction, true);
        ntt_domain_matvec_per_poly_kernel<<<b, t>>>(g_s3ws.d_a, g_s3ws.d_s_ntt, g_s3ws.d_e_ntt,
                                                    g_s3ws.d_out, key_count, k, reduction, true);
    } else if (mapping == QS_MAP_PER_BUTTERFLY_SMEM) {
        const dim3 grid(static_cast<unsigned int>(row_polys), 1U, 1U);
        s3_ntt_forward_smem_kernel<<<grid, 128>>>(g_s3ws.d_s, g_s3ws.d_s_ntt, row_polys, reduction, true);
        s3_ntt_forward_smem_kernel<<<grid, 128>>>(g_s3ws.d_e, g_s3ws.d_e_ntt, row_polys, reduction, true);
        ntt_domain_matvec_butterfly_kernel<<<grid, 128>>>(g_s3ws.d_a, g_s3ws.d_s_ntt, g_s3ws.d_e_ntt,
                                                          g_s3ws.d_out, key_count, k, reduction, true);
    } else {
        return -1;
    }

    if (check_s3_cuda(cudaGetLastError(), "stage3 kernel launch") != 0 ||
        check_s3_cuda(cudaEventRecord(g_s3ws.ev2), "stage3 eventRecord ev2") != 0 ||
        check_s3_cuda(cudaEventSynchronize(g_s3ws.ev2), "stage3 sync") != 0) {
        return -1;
    }

    float gen_ms = 0.0F, comp_ms = 0.0F;
    if (cudaEventElapsedTime(&gen_ms, g_s3ws.ev0, g_s3ws.ev1) != cudaSuccess ||
        cudaEventElapsedTime(&comp_ms, g_s3ws.ev1, g_s3ws.ev2) != cudaSuccess) {
        return -1;
    }

    const auto d2h_start = std::chrono::steady_clock::now();
    if (cudaMemcpy(g_s3ws.h_out.get(), g_s3ws.d_out, se_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -1;
    }
    const auto d2h_stop = std::chrono::steady_clock::now();

    for (std::size_t key = 0; key < key_count; ++key) {
        for (int r = 0; r < k; ++r) {
            results[key].value[r] = g_s3ws.h_out[key * ks + static_cast<std::size_t>(r)];
        }
    }

    if (timing) {
        timing->generation_ms = static_cast<double>(gen_ms);
        timing->transfer_ms =
            std::chrono::duration<double, std::milli>(h2d_stop - h2d_start).count() +
            std::chrono::duration<double, std::milli>(d2h_stop - d2h_start).count();
        timing->compute_ms = static_cast<double>(comp_ms);
        timing->end_to_end_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - total_start).count();
    }
    return 0;
}
