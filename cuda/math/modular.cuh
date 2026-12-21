#ifndef QS_CUDA_MODULAR_CUH
#define QS_CUDA_MODULAR_CUH

#include <cstdint>

namespace qs_cuda_detail {

constexpr int32_t modulus = 3329;

__host__ __device__ inline int32_t mod_reduce(int64_t value)
{
    const int64_t remainder = value % modulus;
    return static_cast<int32_t>(remainder < 0 ? remainder + modulus : remainder);
}

__host__ __device__ inline int32_t mod_add(int64_t left, int64_t right)
{
    return mod_reduce(static_cast<int64_t>(mod_reduce(left)) + mod_reduce(right));
}

__host__ __device__ inline int32_t mod_sub(int64_t left, int64_t right)
{
    return mod_reduce(static_cast<int64_t>(mod_reduce(left)) - mod_reduce(right));
}

__host__ __device__ inline int32_t mod_mul(int64_t left, int64_t right)
{
    return mod_reduce(static_cast<int64_t>(mod_reduce(left)) * mod_reduce(right));
}

} // namespace qs_cuda_detail

#endif
