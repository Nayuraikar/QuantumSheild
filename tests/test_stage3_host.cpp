#include "qs_stage3.h"
#include "sample_ntt.cuh"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int hex_eq(const uint8_t *buf, size_t len, const char *hex_tail, size_t tail_bytes)
{
    const uint8_t *p = buf + (len - tail_bytes);
    for (size_t i = 0; i < tail_bytes; ++i) {
        unsigned int byte_val = 0U;
        char tmp[3] = {hex_tail[2 * i], hex_tail[2 * i + 1], '\0'};
        if (std::sscanf(tmp, "%02x", &byte_val) != 1 || p[i] != static_cast<uint8_t>(byte_val)) {
            return 0;
        }
    }
    return 1;
}

} // namespace

int main()
{
    /* 1. NIST FIPS 202 SHAKE128 test vectors (empty 32B, "abc" 32B, multi-block 512B/256B/200B) */
    {
        uint8_t out512[512];
        qs_shake128_once(nullptr, 0U, out512, sizeof(out512));
        if (!hex_eq(out512, 32U, "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26", 32U) ||
            !hex_eq(out512, 512U, "43e41b45a653f2a5c4492c1add544512dda2529833462b71a41a45be97290b6f", 32U)) {
            std::fprintf(stderr, "SHAKE128 empty-message vector mismatch\n");
            return 1;
        }

        const uint8_t abc[3] = {'a', 'b', 'c'};
        uint8_t out256[256];
        qs_shake128_once(abc, 3U, out256, sizeof(out256));
        if (!hex_eq(out256, 32U, "5881092dd818bf5cf8a3ddb793fbcba74097d5c526a6d35f97b83351940f2cc8", 32U) ||
            !hex_eq(out256, 256U, "75375faad996eb1b9176ecb0f8b2871723d6dbb804e23357e50732f5cfc904b1", 32U)) {
            std::fprintf(stderr, "SHAKE128 'abc' vector mismatch\n");
            return 1;
        }

        uint8_t long_in[200];
        for (int i = 0; i < 200; ++i) long_in[i] = static_cast<uint8_t>(i);
        uint8_t out200[200];
        qs_shake128_once(long_in, 200U, out200, sizeof(out200));
        if (!hex_eq(out200, 200U, "635b9775fc9cb1027c1e431756302e109614ff269d8415f43b504fbdff98605f", 32U)) {
            std::fprintf(stderr, "SHAKE128 multi-block input/output vector mismatch\n");
            return 1;
        }
        std::printf("SHAKE128 NIST + multi-block vectors PASS\n");
    }

    /* 2. Compare serial C qs_sample_ntt vs QS_HD qs_stage3::sample_ntt_34 byte-for-byte */
    for (int trial = 0; trial < 32; ++trial) {
        uint8_t seed[34];
        for (int i = 0; i < 32; ++i) seed[i] = static_cast<uint8_t>((trial * 37 + i * 13) & 0xFF);
        seed[32] = static_cast<uint8_t>(trial & 3);
        seed[33] = static_cast<uint8_t>((trial >> 2) & 3);

        qs_poly_t c_poly{};
        int16_t hd_poly[256];
        if (qs_sample_ntt(seed, &c_poly) != 0) return 1;
        qs_stage3::sample_ntt_34(seed, hd_poly);

        for (int i = 0; i < 256; ++i) {
            if (c_poly.coefficients[i] < 0 || c_poly.coefficients[i] >= 3329 ||
                c_poly.coefficients[i] != hd_poly[i]) {
                std::fprintf(stderr, "SampleNTT C vs QS_HD mismatch at trial=%d coeff=%d\n", trial, i);
                return 1;
            }
        }
    }
    std::printf("SampleNTT serial C vs QS_HD byte-for-byte PASS\n");

    /* 3. Sanity-check qs_matvec_ntt_domain_cpu */
    for (int k = 2; k <= 4; ++k) {
        qs_matvec_ntt_domain_key_t keys[2];
        qs_matvec_result_t res[2];
        if (qs_matvec_ntt_domain_generate(keys, 2U, k, 0x33330000ULL + static_cast<uint64_t>(k)) != 0 ||
            qs_matvec_ntt_domain_cpu(keys, 2U, res) != 0) {
            std::fprintf(stderr, "qs_matvec_ntt_domain_cpu failed for k=%d\n", k);
            return 1;
        }
        for (int key = 0; key < 2; ++key) {
            for (int r = 0; r < k; ++r) {
                for (int c = 0; c < 256; ++c) {
                    if (res[key].value[r].coefficients[c] < 0 ||
                        res[key].value[r].coefficients[c] >= 3329) {
                        return 1;
                    }
                }
            }
        }
    }
    std::printf("Stage 3 CPU NTT-domain matvec PASS\n");
    return 0;
}
