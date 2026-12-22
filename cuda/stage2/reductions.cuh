#ifndef QS_STAGE2_REDUCTIONS_CUH
#define QS_STAGE2_REDUCTIONS_CUH

#include <stdint.h>

#ifdef __CUDACC__
#define QS_HD __host__ __device__
#else
#define QS_HD
#endif

namespace qs_stage2 {

constexpr int32_t kModulus = 3329;

/* Barrett constant: floor(2^26 / 3329) = 20158 (exact floor, not rounded up). */
constexpr uint64_t kBarrettMul = 20158ULL;
constexpr int kBarrettShift = 26;
constexpr int64_t kBarrettMinInput = -67108863LL; /* -(2^26 - 1) */
constexpr int64_t kBarrettMaxInput = 67108863LL;  /*  (2^26 - 1) */

/* Montgomery constants for R = 2^16 = 65536, q = 3329:
 *   -q^-1 mod 2^16 = 3327  (since 3329 * 3327 = 11075583 = 169 * 65536 - 1)
 *   R^2 mod q = 1353
 */
constexpr uint32_t kMontQInvNeg = 3327U;
constexpr uint32_t kMontR2ModQ = 1353U;
constexpr uint32_t kMontMinInput = 0U;
constexpr uint32_t kMontMaxInput = 3329U * 65536U - 1U; /* 218169343 */

/* 1. Standard % q reduction.
 * Valid input range: [INT64_MIN, INT64_MAX]
 * Output range: [0, 3328]
 */
QS_HD inline int32_t mod_q_reduce(int64_t value)
{
    int64_t r = value % kModulus;
    if (r < 0) {
        r += kModulus;
    }
    return static_cast<int32_t>(r);
}

QS_HD inline int32_t mod_q_add(int32_t left, int32_t right)
{
    return mod_q_reduce(static_cast<int64_t>(left) + static_cast<int64_t>(right));
}

QS_HD inline int32_t mod_q_sub(int32_t left, int32_t right)
{
    return mod_q_reduce(static_cast<int64_t>(left) - static_cast<int64_t>(right));
}

QS_HD inline int32_t mod_q_mul(int32_t left, int32_t right)
{
    return mod_q_reduce(static_cast<int64_t>(left) * static_cast<int64_t>(right));
}

/* 2. Barrett reduction using floor(2^26 / 3329) = 20158.
 * Valid input range: [-(2^26 - 1), 2^26 - 1] = [-67108863, 67108863]
 * Output range: [0, 3328]
 */
QS_HD inline int32_t barrett_reduce(int64_t value)
{
    if (value >= 0) {
        const uint64_t uv = static_cast<uint64_t>(value);
        const uint64_t q_hat = (uv * kBarrettMul) >> kBarrettShift;
        int32_t r = static_cast<int32_t>(uv - q_hat * static_cast<uint64_t>(kModulus));
        if (r >= kModulus) {
            r -= kModulus;
        }
        return r;
    }
    const uint64_t ax = static_cast<uint64_t>(-value);
    const uint64_t q_hat = (ax * kBarrettMul) >> kBarrettShift;
    int32_t r = -static_cast<int32_t>(ax - q_hat * static_cast<uint64_t>(kModulus));
    if (r <= -kModulus) {
        r += kModulus;
    }
    if (r < 0) {
        r += kModulus;
    }
    return r;
}

QS_HD inline int32_t barrett_add(int32_t left, int32_t right)
{
    return barrett_reduce(static_cast<int64_t>(left) + static_cast<int64_t>(right));
}

QS_HD inline int32_t barrett_sub(int32_t left, int32_t right)
{
    return barrett_reduce(static_cast<int64_t>(left) - static_cast<int64_t>(right));
}

QS_HD inline int32_t barrett_mul(int32_t left, int32_t right)
{
    return barrett_reduce(static_cast<int64_t>(left) * static_cast<int64_t>(right));
}

/* 3. Montgomery reduction with R = 2^16 = 65536.
 * Valid input range for mont_reduce: [0, q*R - 1] = [0, 218169343]
 * Output range: [0, 3328], equal to (value * R^-1) mod 3329.
 */
QS_HD inline int32_t mont_reduce(uint32_t value)
{
    const uint32_t m = (value * kMontQInvNeg) & 0xFFFFU;
    uint32_t t = (value + m * static_cast<uint32_t>(kModulus)) >> 16U;
    if (t >= static_cast<uint32_t>(kModulus)) {
        t -= static_cast<uint32_t>(kModulus);
    }
    return static_cast<int32_t>(t);
}

QS_HD inline int32_t to_mont(int32_t value)
{
    const int32_t canon = mod_q_reduce(value);
    return mont_reduce(static_cast<uint32_t>(canon) * kMontR2ModQ);
}

QS_HD inline int32_t from_mont(int32_t value_mont)
{
    return mont_reduce(static_cast<uint32_t>(value_mont));
}

QS_HD inline int32_t mont_add(int32_t left, int32_t right)
{
    uint32_t s = static_cast<uint32_t>(left) + static_cast<uint32_t>(right);
    if (s >= static_cast<uint32_t>(kModulus)) {
        s -= static_cast<uint32_t>(kModulus);
    }
    return static_cast<int32_t>(s);
}

QS_HD inline int32_t mont_sub(int32_t left, int32_t right)
{
    int32_t d = left - right;
    if (d < 0) {
        d += kModulus;
    }
    return d;
}

QS_HD inline int32_t mont_mul(int32_t left_mont, int32_t right_mont)
{
    return mont_reduce(static_cast<uint32_t>(left_mont) * static_cast<uint32_t>(right_mont));
}

} // namespace qs_stage2

#endif
