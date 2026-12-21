#include "modular.cuh"
#include "kernels/qs_cuda_kernels.cuh"

#include <cstdint>

namespace {

constexpr int coefficients_per_polynomial = 256;
constexpr int threads_per_block = 256;

__global__ void modular_kernel(const int64_t *left, const int64_t *right,
                               int32_t *output, std::size_t count, int operation)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    switch (operation) {
    case 0:
        output[index] = qs_cuda_detail::mod_reduce(left[index]);
        break;
    case 1:
        output[index] = qs_cuda_detail::mod_add(left[index], right[index]);
        break;
    case 2:
        output[index] = qs_cuda_detail::mod_sub(left[index], right[index]);
        break;
    case 3:
        output[index] = qs_cuda_detail::mod_mul(left[index], right[index]);
        break;
    default:
        return;
    }
}

__global__ void polynomial_kernel(const int16_t *left, const int16_t *right,
                                 int16_t *output, int operation)
{
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= coefficients_per_polynomial) {
        return;
    }
    if (operation == 0) {
        output[index] = static_cast<int16_t>(qs_cuda_detail::mod_reduce(left[index]));
    } else if (operation == 1) {
        output[index] = static_cast<int16_t>(qs_cuda_detail::mod_add(left[index], right[index]));
    } else if (operation == 2) {
        output[index] = static_cast<int16_t>(qs_cuda_detail::mod_sub(left[index], right[index]));
    }
}

} // namespace

cudaError_t qs_cuda_launch_modular(const int64_t *left, const int64_t *right,
                                   int32_t *output, std::size_t count,
                                   int operation, cudaStream_t stream)
{
    if (count == 0U) {
        return cudaSuccess;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        (count + static_cast<std::size_t>(threads_per_block) - 1U) /
        static_cast<std::size_t>(threads_per_block));
    modular_kernel<<<blocks, threads_per_block, 0U, stream>>>(
        left, right, output, count, operation);
    return cudaGetLastError();
}

cudaError_t qs_cuda_launch_poly(const int16_t *left, const int16_t *right,
                                int16_t *output, int operation,
                                cudaStream_t stream)
{
    polynomial_kernel<<<1, threads_per_block, 0U, stream>>>(left, right, output, operation);
    return cudaGetLastError();
}

cudaError_t qs_cuda_launch_poly_reduce(const int16_t *input, int16_t *output,
                                       cudaStream_t stream)
{
    return qs_cuda_launch_poly(input, nullptr, output, 0, stream);
}
