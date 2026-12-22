#include "qs_math.h"
#include "qs_stage2.h"
#include "reductions.cuh"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <limits>

int main()
{
    /* 1. Test mod_q_reduce on boundary and strided int64 values */
    {
        const int64_t special[] = {
            std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::min() + 1,
            -3330, -3329, -3328, -1, 0, 1, 3328, 3329, 3330,
            std::numeric_limits<int64_t>::max() - 1,
            std::numeric_limits<int64_t>::max()
        };
        for (int64_t x : special) {
            const int32_t got = qs_stage2::mod_q_reduce(x);
            const int32_t exp = qs_mod_reduce(x);
            if (got != exp || got < 0 || got >= 3329) {
                std::fprintf(stderr, "mod_q_reduce mismatch at %" PRId64 ": got %d exp %d\n", x, got, exp);
                return 1;
            }
        }
    }

    /* 2. Exhaustive Barrett test over [-67108863, 67108863] */
    {
        int32_t min_out = 3329, max_out = -1;
        for (int64_t x = qs_stage2::kBarrettMinInput; x <= qs_stage2::kBarrettMaxInput; ++x) {
            const int32_t got = qs_stage2::barrett_reduce(x);
            const int32_t exp = qs_mod_reduce(x);
            if (got != exp || got < 0 || got >= 3329) {
                std::fprintf(stderr, "barrett_reduce mismatch at %" PRId64 ": got %d exp %d\n", x, got, exp);
                return 1;
            }
            if (got < min_out) min_out = got;
            if (got > max_out) max_out = got;
        }
        std::printf("Barrett exhaustive PASS: input=[%" PRId64 ", %" PRId64 "] output=[%d, %d]\n",
                    qs_stage2::kBarrettMinInput, qs_stage2::kBarrettMaxInput, min_out, max_out);
    }

    /* 3. Exhaustive Montgomery test over [0, 3329 * 65536 - 1] = [0, 218169343] */
    {
        /* R^-1 mod 3329: 65536 * 169 = 11075584 = 3327 * 3329 + 1 -> R^-1 = 169 */
        constexpr uint64_t kRInv = 169ULL;
        int32_t min_out = 3329, max_out = -1;
        for (uint32_t x = qs_stage2::kMontMinInput; x <= qs_stage2::kMontMaxInput; ++x) {
            const int32_t got = qs_stage2::mont_reduce(x);
            const int32_t exp = static_cast<int32_t>((static_cast<uint64_t>(x) * kRInv) % 3329ULL);
            if (got != exp || got < 0 || got >= 3329) {
                std::fprintf(stderr, "mont_reduce mismatch at %u: got %d exp %d\n", x, got, exp);
                return 1;
            }
            if (got < min_out) min_out = got;
            if (got > max_out) max_out = got;
        }
        std::printf("Montgomery exhaustive PASS: input=[%u, %u] output=[%d, %d]\n",
                    qs_stage2::kMontMinInput, qs_stage2::kMontMaxInput, min_out, max_out);
    }

    /* 4. Exhaustive mont_mul / to_mont / from_mont over all [0, 3328] x [0, 3328] */
    for (int32_t a = 0; a < 3329; ++a) {
        const int32_t am = qs_stage2::to_mont(a);
        if (qs_stage2::from_mont(am) != a) {
            std::fprintf(stderr, "to_mont/from_mont roundtrip failed at %d\n", a);
            return 1;
        }
        for (int32_t b = 0; b < 3329; ++b) {
            const int32_t bm = qs_stage2::to_mont(b);
            const int32_t pm = qs_stage2::mont_mul(am, bm);
            const int32_t got = qs_stage2::from_mont(pm);
            const int32_t exp = qs_mod_mul(a, b);
            if (got != exp) {
                std::fprintf(stderr, "mont_mul mismatch at (%d, %d): got %d exp %d\n", a, b, got, exp);
                return 1;
            }
        }
    }
    std::printf("Montgomery all-pairs [0,3328]x[0,3328] PASS\n");
    return 0;
}
