#include "../math/modular.cuh"
#include "kernels/qs_cuda_kernels.cuh"

#include <limits>

namespace {

__device__ unsigned int bit_reverse_7(unsigned int value)
{
    unsigned int reversed = 0U;
    for (unsigned int bit = 0U; bit < 7U; ++bit) {
        reversed = (reversed << 1U) | (value & 1U);
        value >>= 1U;
    }
    return reversed;
}

__device__ int32_t modular_power(int32_t base, unsigned int exponent)
{
    int32_t result = 1;
    int32_t factor = base;
    while (exponent != 0U) {
        if ((exponent & 1U) != 0U) {
            result = qs_cuda_detail::mod_mul(result, factor);
        }
        factor = qs_cuda_detail::mod_mul(factor, factor);
        exponent >>= 1U;
    }
    return result;
}

__global__ void base_multiply_kernel(const int16_t *left, const int16_t *right,
                                     int16_t *output)
{
    /* One thread handles one pair in T_q, i.e. one quadratic residue. */
    const unsigned int component = threadIdx.x;
    const unsigned int coefficient = 2U * component;
    const int32_t gamma = modular_power(17, 2U * bit_reverse_7(component) + 1U);
    const int32_t a0 = qs_cuda_detail::mod_reduce(left[coefficient]);
    const int32_t a1 = qs_cuda_detail::mod_reduce(left[coefficient + 1U]);
    const int32_t b0 = qs_cuda_detail::mod_reduce(right[coefficient]);
    const int32_t b1 = qs_cuda_detail::mod_reduce(right[coefficient + 1U]);
    output[coefficient] = static_cast<int16_t>(qs_cuda_detail::mod_add(
        qs_cuda_detail::mod_mul(a0, b0),
        qs_cuda_detail::mod_mul(qs_cuda_detail::mod_mul(a1, b1), gamma)));
    output[coefficient + 1U] = static_cast<int16_t>(qs_cuda_detail::mod_add(
        qs_cuda_detail::mod_mul(a0, b1), qs_cuda_detail::mod_mul(a1, b0)));
}

__global__ void base_multiply_batch_kernel(const int16_t *left, const int16_t *right,
                                           int16_t *output, std::size_t batch_count)
{
    const std::size_t polynomial = blockIdx.x;
    const unsigned int component = threadIdx.x;
    if (polynomial >= batch_count || component >= 128U) return;
    const std::size_t base = polynomial * 256U;
    const unsigned int coefficient = 2U * component;
    const int32_t gamma = modular_power(17, 2U * bit_reverse_7(component) + 1U);
    const int32_t a0 = qs_cuda_detail::mod_reduce(left[base + coefficient]);
    const int32_t a1 = qs_cuda_detail::mod_reduce(left[base + coefficient + 1U]);
    const int32_t b0 = qs_cuda_detail::mod_reduce(right[base + coefficient]);
    const int32_t b1 = qs_cuda_detail::mod_reduce(right[base + coefficient + 1U]);
    output[base + coefficient] = static_cast<int16_t>(qs_cuda_detail::mod_add(
        qs_cuda_detail::mod_mul(a0, b0), qs_cuda_detail::mod_mul(
            qs_cuda_detail::mod_mul(a1, b1), gamma)));
    output[base + coefficient + 1U] = static_cast<int16_t>(qs_cuda_detail::mod_add(
        qs_cuda_detail::mod_mul(a0, b1), qs_cuda_detail::mod_mul(a1, b0)));
}

} // namespace

cudaError_t qs_cuda_launch_ntt_multiply(const int16_t *left, const int16_t *right,
                                       int16_t *output, cudaStream_t stream)
{
    base_multiply_kernel<<<1, 128, 0U, stream>>>(left, right, output);
    return cudaGetLastError();
}

cudaError_t qs_cuda_launch_ntt_multiply_batch(const int16_t *left, const int16_t *right,
                                              int16_t *output, std::size_t batch_count,
                                              cudaStream_t stream)
{
    if (batch_count == 0U) return cudaSuccess;
    if (batch_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    base_multiply_batch_kernel<<<static_cast<unsigned int>(batch_count), 128, 0U, stream>>>(
        left, right, output, batch_count);
    return cudaGetLastError();
}
