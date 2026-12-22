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

    /* 1. Standalone NTT / INTT across batch sizes 1, 16, 17, 256 */
    const std::size_t key_counts[] = {1U, 16U, 17U, 256U};
    for (std::size_t kci = 0; kci < 4; ++kci) {
        const std::size_t batch = key_counts[kci];
        std::vector<qs_poly_t> input(batch), exp_fwd(batch), exp_inv(batch);
        std::vector<qs_poly_t> got_fwd(batch), got_inv(batch);

        uint32_t s = 0x51A9E1U ^ static_cast<uint32_t>(batch);
        for (std::size_t p = 0; p < batch; ++p) {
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
                if (qs_cuda_ntt_forward_mapping(input.data(), got_fwd.data(), batch,
                                                mappings[m], reductions[r]) != 0 ||
                    qs_cuda_ntt_inverse_mapping(exp_fwd.data(), got_inv.data(), batch,
                                                mappings[m], reductions[r]) != 0) {
                    std::fprintf(stderr, "CUDA Stage 1 NTT launch failed (%s, %s, batch=%zu)\n",
                                 map_names[m], red_names[r], batch);
                    return 1;
                }
                for (std::size_t p = 0; p < batch; ++p) {
                    if (!poly_eq(exp_fwd[p], got_fwd[p]) || !poly_eq(exp_inv[p], got_inv[p])) {
                        std::fprintf(stderr, "CUDA Stage 1 NTT/INTT mismatch (%s, %s, batch=%zu, poly=%zu)\n",
                                     map_names[m], red_names[r], batch, p);
                        return 1;
                    }
                }
            }
        }
    }

    /* 2. Full t = A*s + e for k=2,3,4 and key_count=1,16,17,256, repeated 3 times */
    for (int k = 2; k <= 4; ++k) {
        for (std::size_t kci = 0; kci < 4; ++kci) {
            const std::size_t nkeys = key_counts[kci];
            std::vector<qs_matvec_key_t> keys(nkeys);
            std::vector<qs_matvec_result_t> exp_mv(nkeys), got_mv(nkeys);
            if (qs_matvec_generate(keys.data(), nkeys, k, 0xBEEF0000ULL + k + nkeys) != 0 ||
                qs_matvec_ntt(keys.data(), nkeys, exp_mv.data()) != 0) {
                return 1;
            }
            for (int m = 0; m < 3; ++m) {
                for (int r = 0; r < 3; ++r) {
                    for (int rep = 0; rep < 3; ++rep) {
                        if (qs_cuda_matvec_mapping(keys.data(), nkeys, got_mv.data(),
                                                   mappings[m], reductions[r], nullptr) != 0) {
                            std::fprintf(stderr, "CUDA Stage 1 matvec launch failed (%s, %s, k=%d, keys=%zu, rep=%d)\n",
                                         map_names[m], red_names[r], k, nkeys, rep);
                            return 1;
                        }
                        for (std::size_t key = 0; key < nkeys; ++key) {
                            for (int row = 0; row < k; ++row) {
                                for (int c = 0; c < 256; ++c) {
                                    if (exp_mv[key].value[row].coefficients[c] !=
                                        got_mv[key].value[row].coefficients[c]) {
                                        std::fprintf(stderr,
                                            "CUDA Stage 1 matvec mismatch (%s, %s, k=%d, keys=%zu, rep=%d, key=%zu, row=%d, coeff=%d, exp=%d, got=%d)\n",
                                            map_names[m], red_names[r], k, nkeys, rep, key, row, c,
                                            exp_mv[key].value[row].coefficients[c],
                                            got_mv[key].value[row].coefficients[c]);
                                        return 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        std::printf("CUDA Stage 1 PASS: k=%d (keys=1,16,17,256 x 3 reps)\n", k);
    }
    return 0;
}
