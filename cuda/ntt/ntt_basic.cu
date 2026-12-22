#include "../math/modular.cuh"
#include "kernels/qs_cuda_kernels.cuh"

#include <cstdint>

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

__global__ void forward_stage_kernel(int16_t *coefficients, int length,
                                     unsigned int twiddle_base)
{
    /* One CUDA thread owns one butterfly; every stage is a distinct ordered launch. */
    const int butterfly = static_cast<int>(threadIdx.x);
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const int lower = start + offset;
    const int upper = lower + length;
    const unsigned int twiddle_index = twiddle_base + static_cast<unsigned int>(group);
    const int32_t zeta = modular_power(17, bit_reverse_7(twiddle_index));
    const int32_t lower_value = coefficients[lower];
    const int32_t upper_value = coefficients[upper];
    const int32_t product = qs_cuda_detail::mod_mul(zeta, upper_value);
    coefficients[upper] = static_cast<int16_t>(
        qs_cuda_detail::mod_sub(lower_value, product));
    coefficients[lower] = static_cast<int16_t>(
        qs_cuda_detail::mod_add(lower_value, product));
}

} // namespace

cudaError_t qs_cuda_launch_ntt_forward(const int16_t *input, int16_t *output,
                                       cudaStream_t stream)
{
    cudaError_t status = qs_cuda_launch_poly_reduce(input, output, stream);
    if (status != cudaSuccess) {
        return status;
    }

    unsigned int twiddle_base = 1U;
    for (int length = 128; length >= 2; length /= 2) {
        forward_stage_kernel<<<1, 128, 0U, stream>>>(output, length, twiddle_base);
        status = cudaGetLastError();
        if (status != cudaSuccess) {
            return status;
        }
        twiddle_base += static_cast<unsigned int>(256 / (2 * length));
    }
    return cudaSuccess;
}
