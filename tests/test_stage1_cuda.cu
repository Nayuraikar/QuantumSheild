#include "qs_matvec.h"
#include "qs_ntt.h"
#include "qs_stage1.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

bool poly_eq(const qs_poly_t &a, const qs_poly_t &b)
{
    for (int i = 0; i < 256; ++i) {
        if (a.coefficients[i] != b.coefficients[i]) return false;
    }
    return true;
}

} // namespace

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "Skipping CUDA Stage 1 test: no CUDA device available.\n");
        return 77;
    }

    const qs_mapping_mode_t mappings[] = {
        QS_MAP_PER_KEY, QS_MAP_PER_POLY, QS_MAP_PER_BUTTERFLY_SMEM
    };
    const char *map_names[] = {"per_key", "per_poly", "per_butterfly_smem"};
    const qs_reduction_mode_t reductions[] = {
        QS_RED_MOD_Q, QS_RED_BARRETT, QS_RED_MONTGOMERY
    };
    const char *red_names[] = {"mod_q", "barrett", "montgomery"};

    constexpr std::size_t kBatch = 16;
    std::vector<qs_poly_t> input(kBatch), exp_fwd(kBatch), exp_inv(kBatch);
    std::vector<qs_poly_t> got_fwd(kBatch), got_inv(kBatch);

    uint32_t s = 0x51A9E1U;
    for (std::size_t p = 0; p < kBatch; ++p) {
        for (int i = 0; i < 256; ++i) {
            s = s * 1664525U + 1013904223U;
            input[p].coefficients[i] = static_cast<int16_t>(static_cast<int32_t>(s % 6658U) - 3329);
        }
        if (qs_ntt_forward(&input[p], &exp_fwd[p]) != 0 ||
            qs_ntt_inverse(&exp_fwd[p], &exp_inv[p]) != 0) {
            return 1;
        }
    }

    for (int m = 0; m < 3; ++m) {
        for (int r = 0; r < 3; ++r) {
            if (qs_cuda_ntt_forward_mapping(input.data(), got_fwd.data(), kBatch,
                                            mappings[m], reductions[r]) != 0 ||
                qs_cuda_ntt_inverse_mapping(exp_fwd.data(), got_inv.data(), kBatch,
                                            mappings[m], reductions[r]) != 0) {
                std::fprintf(stderr, "CUDA Stage 1 NTT launch failed (%s, %s)\n",
                             map_names[m], red_names[r]);
                return 1;
            }
            for (std::size_t p = 0; p < kBatch; ++p) {
                if (!poly_eq(exp_fwd[p], got_fwd[p]) || !poly_eq(exp_inv[p], got_inv[p])) {
                    std::fprintf(stderr, "CUDA Stage 1 NTT/INTT mismatch (%s, %s, poly=%zu)\n",
                                 map_names[m], red_names[r], p);
                    return 1;
                }
            }

            for (int k = 2; k <= 4; ++k) {
                std::vector<qs_matvec_key_t> keys(kBatch);
                std::vector<qs_matvec_result_t> exp_mv(kBatch), got_mv(kBatch);
                if (qs_matvec_generate(keys.data(), kBatch, k, 0xBEEF0000ULL + k) != 0 ||
                    qs_matvec_ntt(keys.data(), kBatch, exp_mv.data()) != 0) {
                    return 1;
                }
                if (qs_cuda_matvec_mapping(keys.data(), kBatch, got_mv.data(),
                                           mappings[m], reductions[r], nullptr) != 0) {
                    std::fprintf(stderr, "CUDA Stage 1 matvec launch failed (%s, %s, k=%d)\n",
                                 map_names[m], red_names[r], k);
                    return 1;
                }
                for (std::size_t key = 0; key < kBatch; ++key) {
                    for (int row = 0; row < k; ++row) {
                        if (!poly_eq(exp_mv[key].value[row], got_mv[key].value[row])) {
                            std::fprintf(stderr, "CUDA Stage 1 matvec mismatch (%s, %s, k=%d, key=%zu, row=%d)\n",
                                         map_names[m], red_names[r], k, key, row);
                            return 1;
                        }
                    }
                }
            }
            std::printf("CUDA Stage 1 PASS: %s + %s\n", map_names[m], red_names[r]);
        }
    }
    return 0;
}
