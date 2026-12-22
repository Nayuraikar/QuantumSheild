#include "qs_stage3.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "Skipping CUDA Stage 3 test: no CUDA device available.\n");
        return 77;
    }

    const qs_mapping_mode_t mappings[] = {
        QS_MAP_PER_KEY, QS_MAP_PER_POLY, QS_MAP_PER_BUTTERFLY_SMEM
    };
    const qs_reduction_mode_t reductions[] = {
        QS_RED_MOD_Q, QS_RED_BARRETT, QS_RED_MONTGOMERY
    };
    const std::size_t key_counts[] = {1U, 16U, 17U, 256U};

    for (int k = 2; k <= 4; ++k) {
        for (std::size_t kci = 0; kci < 4; ++kci) {
            const std::size_t kKeys = key_counts[kci];
            std::vector<qs_matvec_ntt_domain_key_t> keys(kKeys);
            if (qs_matvec_ntt_domain_generate(keys.data(), kKeys, k, 0x77770000ULL + k + kKeys) != 0) {
                return 1;
            }

            /* 1. Verify SampleNTT CUDA vs serial C byte-for-byte */
            std::vector<uint8_t> rhos(kKeys * 32U);
            std::vector<qs_poly_t> gpu_mats(kKeys * static_cast<std::size_t>(k * k));
            for (std::size_t i = 0; i < kKeys; ++i) {
                std::memcpy(&rhos[i * 32U], keys[i].rho, 32U);
            }
            if (qs_cuda_sample_matrix_a(rhos.data(), kKeys, k, gpu_mats.data()) != 0) {
                std::fprintf(stderr, "qs_cuda_sample_matrix_a failed (k=%d, keys=%zu)\n", k, kKeys);
                return 1;
            }
            for (std::size_t i = 0; i < kKeys; ++i) {
                qs_poly_t cpu_mat[QS_MATVEC_MAX_K][QS_MATVEC_MAX_K];
                if (qs_generate_matrix_a_cpu(keys[i].rho, k, cpu_mat) != 0) return 1;
                for (int r = 0; r < k; ++r) {
                    for (int c = 0; c < k; ++c) {
                        const qs_poly_t &gp = gpu_mats[i * static_cast<std::size_t>(k * k) +
                                                       static_cast<std::size_t>(r * k + c)];
                        if (std::memcmp(&cpu_mat[r][c], &gp, sizeof(qs_poly_t)) != 0) {
                            std::fprintf(stderr, "SampleNTT GPU vs CPU byte mismatch (k=%d, keys=%zu, key=%zu, r=%d, c=%d)\n",
                                         k, kKeys, i, r, c);
                            return 1;
                        }
                    }
                }
            }

            /* 2. Verify NTT-domain matvec across mappings & reductions, repeated 3 times */
            std::vector<qs_matvec_result_t> cpu_res(kKeys), gpu_res(kKeys);
            if (qs_matvec_ntt_domain_cpu(keys.data(), kKeys, cpu_res.data()) != 0) return 1;
            for (int m = 0; m < 3; ++m) {
                for (int r = 0; r < 3; ++r) {
                    for (int rep = 0; rep < 3; ++rep) {
                        if (qs_cuda_matvec_ntt_domain(keys.data(), kKeys, gpu_res.data(),
                                                      mappings[m], reductions[r], nullptr) != 0) {
                            std::fprintf(stderr, "qs_cuda_matvec_ntt_domain failed (k=%d, keys=%zu, m=%d, r=%d, rep=%d)\n",
                                         k, kKeys, m, r, rep);
                            return 1;
                        }
                        if (std::memcmp(cpu_res.data(), gpu_res.data(), kKeys * sizeof(qs_matvec_result_t)) != 0) {
                            std::fprintf(stderr, "NTT-domain matvec GPU vs CPU mismatch (k=%d, keys=%zu, m=%d, r=%d, rep=%d)\n",
                                         k, kKeys, m, r, rep);
                            return 1;
                        }
                    }
                }
            }
        }
        std::printf("CUDA Stage 3 PASS (k=%d, keys=1,16,17,256 x 3 reps)\n", k);
    }
    return 0;
}
