#include "ntt_mappings_detail.cuh"
#include "qs_matvec.h"
#include "qs_ntt.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

uint32_t lcg(uint32_t &s)
{
    s = s * 1664525U + 1013904223U;
    return s;
}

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
    const int reductions[] = {QS_RED_MOD_Q, QS_RED_BARRETT, QS_RED_MONTGOMERY};
    const char *red_names[] = {"mod_q", "barrett", "montgomery"};
    uint32_t seed = 0x12345678U;

    for (int r_idx = 0; r_idx < 3; ++r_idx) {
        const int red = reductions[r_idx];
        for (int trial = 0; trial < 32; ++trial) {
            qs_poly_t in{};
            for (int i = 0; i < 256; ++i) {
                in.coefficients[i] = static_cast<int16_t>(static_cast<int32_t>(lcg(seed) % 6658U) - 3329);
            }

            qs_poly_t exp_fwd{}, exp_inv{}, got_fwd{}, got_inv{};
            if (qs_ntt_forward(&in, &exp_fwd) != 0 || qs_ntt_inverse(&exp_fwd, &exp_inv) != 0) {
                return 1;
            }
            qs_stage1::ntt_forward_poly_seq(in.coefficients, got_fwd.coefficients, red, false);
            qs_stage1::ntt_inverse_poly_seq(got_fwd.coefficients, got_inv.coefficients, red, false);

            if (!poly_eq(exp_fwd, got_fwd)) {
                std::fprintf(stderr, "Stage 1 host forward NTT mismatch (%s, trial %d)\n", red_names[r_idx], trial);
                return 1;
            }
            if (!poly_eq(exp_inv, got_inv)) {
                std::fprintf(stderr, "Stage 1 host inverse NTT mismatch (%s, trial %d)\n", red_names[r_idx], trial);
                return 1;
            }

            /* Also test butterfly-step-by-step (simulating 128 threads + barrier per layer) */
            qs_poly_t smem_fwd{}, smem_inv{};
            for (int i = 0; i < 256; ++i) {
                smem_fwd.coefficients[i] = static_cast<int16_t>(qs_stage1::red_to_domain(in.coefficients[i], red));
            }
            unsigned int tb = 1U;
            for (int len = 128; len >= 2; len /= 2) {
                for (int b = 0; b < 128; ++b) {
                    qs_stage1::forward_butterfly(smem_fwd.coefficients, b, len, tb, red);
                }
                tb += static_cast<unsigned int>(256 / (2 * len));
            }
            for (int i = 0; i < 256; ++i) {
                smem_inv.coefficients[i] = smem_fwd.coefficients[i];
            }
            unsigned int ti = 127U;
            for (int len = 2; len <= 128; len *= 2) {
                for (int b = 0; b < 128; ++b) {
                    qs_stage1::inverse_butterfly(smem_inv.coefficients, b, len, ti, red);
                }
                ti -= static_cast<unsigned int>(256 / (2 * len));
            }
            const int32_t inv_n = qs_stage1::red_to_domain(3303, red);
            for (int i = 0; i < 256; ++i) {
                smem_inv.coefficients[i] = static_cast<int16_t>(
                    qs_stage1::red_from_domain(qs_stage1::red_mul(smem_inv.coefficients[i], inv_n, red), red));
            }
            if (!poly_eq(exp_inv, smem_inv)) {
                std::fprintf(stderr, "Stage 1 host butterfly-step roundtrip mismatch (%s)\n", red_names[r_idx]);
                return 1;
            }
        }

        /* Test matvec_per_key_seq against qs_matvec_ntt */
        for (int k = 2; k <= 4; ++k) {
            constexpr std::size_t N = 4;
            std::vector<qs_matvec_key_t> keys(N);
            std::vector<qs_matvec_result_t> exp(N), got(N);
            if (qs_matvec_generate(keys.data(), N, k, 0xCAFE0000ULL + static_cast<uint64_t>(k)) != 0 ||
                qs_matvec_ntt(keys.data(), N, exp.data()) != 0) {
                return 1;
            }
            for (std::size_t i = 0; i < N; ++i) {
                qs_stage1::matvec_per_key_seq(keys[i], got[i], red);
                for (int row = 0; row < k; ++row) {
                    if (!poly_eq(exp[i].value[row], got[i].value[row])) {
                        std::fprintf(stderr, "Stage 1 host matvec mismatch (%s, k=%d, key=%zu, row=%d)\n",
                                     red_names[r_idx], k, i, row);
                        return 1;
                    }
                }
            }
        }
        std::printf("Stage 1 host NTT/INTT/matvec PASS (%s)\n", red_names[r_idx]);
    }
    return 0;
}
