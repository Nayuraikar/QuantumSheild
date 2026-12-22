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

__global__ void inverse_stage_kernel(int16_t *coefficients, int length,
                                     unsigned int twiddle_index)
{
    /* The inverse uses the same butterfly ownership and reverses stage/twiddle order. */
    const int butterfly = static_cast<int>(threadIdx.x);
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const int lower = start + offset;
    const int upper = lower + length;
    const unsigned int index = twiddle_index - static_cast<unsigned int>(group);
    const int32_t zeta = modular_power(17, bit_reverse_7(index));
    const int32_t lower_value = coefficients[lower];
    const int32_t upper_value = coefficients[upper];
    coefficients[lower] = static_cast<int16_t>(
        qs_cuda_detail::mod_add(lower_value, upper_value));
    coefficients[upper] = static_cast<int16_t>(qs_cuda_detail::mod_mul(
        zeta, qs_cuda_detail::mod_sub(upper_value, lower_value)));
}

__global__ void inverse_scale_kernel(int16_t *coefficients)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < 256) {
        coefficients[index] = static_cast<int16_t>(
            qs_cuda_detail::mod_mul(coefficients[index], 3303));
    }
}

__global__ void inverse_batch_reduce_kernel(const int16_t *input, int16_t *output,
                                            std::size_t batch_count)
{
    const std::size_t polynomial = blockIdx.x;
    const unsigned int coefficient = threadIdx.x;
    if (polynomial < batch_count && coefficient < 256U) {
        const std::size_t index = polynomial * 256U + coefficient;
        output[index] = static_cast<int16_t>(qs_cuda_detail::mod_reduce(input[index]));
    }
}

__global__ void inverse_batch_stage_kernel(int16_t *coefficients, int length,
                                           unsigned int twiddle_index,
                                           std::size_t batch_count)
{
    const std::size_t polynomial = blockIdx.x;
    const int butterfly = static_cast<int>(threadIdx.x);
    if (polynomial >= batch_count || butterfly >= 128) return;
    const int group = butterfly / length;
    const int offset = butterfly % length;
    const int start = group * 2 * length;
    const std::size_t base = polynomial * 256U;
    const std::size_t lower = base + static_cast<std::size_t>(start + offset);
    const std::size_t upper = lower + static_cast<std::size_t>(length);
    const unsigned int index = twiddle_index - static_cast<unsigned int>(group);
    const int32_t zeta = modular_power(17, bit_reverse_7(index));
    const int32_t lower_value = coefficients[lower];
    const int32_t upper_value = coefficients[upper];
    coefficients[lower] = static_cast<int16_t>(qs_cuda_detail::mod_add(lower_value, upper_value));
    coefficients[upper] = static_cast<int16_t>(qs_cuda_detail::mod_mul(
        zeta, qs_cuda_detail::mod_sub(upper_value, lower_value)));
}

__global__ void inverse_batch_scale_kernel(int16_t *coefficients,
                                           std::size_t batch_count)
{
    const std::size_t polynomial = blockIdx.x;
    const unsigned int coefficient = threadIdx.x;
    if (polynomial < batch_count && coefficient < 256U) {
        const std::size_t index = polynomial * 256U + coefficient;
        coefficients[index] = static_cast<int16_t>(
            qs_cuda_detail::mod_mul(coefficients[index], 3303));
    }
}

} // namespace

cudaError_t qs_cuda_launch_ntt_inverse(const int16_t *input, int16_t *output,
                                       cudaStream_t stream)
{
    cudaError_t status = qs_cuda_launch_poly_reduce(input, output, stream);
    if (status != cudaSuccess) {
        return status;
    }

    unsigned int twiddle_index = 127U;
    for (int length = 2; length <= 128; length *= 2) {
        inverse_stage_kernel<<<1, 128, 0U, stream>>>(output, length, twiddle_index);
        status = cudaGetLastError();
        if (status != cudaSuccess) {
            return status;
        }
        twiddle_index -= static_cast<unsigned int>(256 / (2 * length));
    }
    inverse_scale_kernel<<<1, 256, 0U, stream>>>(output);
    return cudaGetLastError();
}

cudaError_t qs_cuda_launch_ntt_inverse_batch(const int16_t *input, int16_t *output,
                                             std::size_t batch_count,
                                             cudaStream_t stream)
{
    if (batch_count == 0U) return cudaSuccess;
    if (batch_count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cudaErrorInvalidValue;
    const dim3 grid(static_cast<unsigned int>(batch_count), 1U, 1U);
    inverse_batch_reduce_kernel<<<grid, 256, 0U, stream>>>(input, output, batch_count);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    unsigned int twiddle_index = 127U;
    for (int length = 2; length <= 128; length *= 2) {
        inverse_batch_stage_kernel<<<grid, 128, 0U, stream>>>(output, length,
                                                              twiddle_index, batch_count);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        twiddle_index -= static_cast<unsigned int>(256 / (2 * length));
    }
    inverse_batch_scale_kernel<<<grid, 256, 0U, stream>>>(output, batch_count);
    return cudaGetLastError();
}
