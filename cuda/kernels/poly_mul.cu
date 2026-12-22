#include "kernels/qs_cuda_kernels.cuh"

cudaError_t qs_cuda_launch_poly_mul(const int16_t *left, const int16_t *right,
                                    int16_t *output, int16_t *left_ntt,
                                    int16_t *right_ntt, int16_t *product_ntt,
                                    cudaStream_t stream)
{
    cudaError_t status = qs_cuda_launch_ntt_forward(left, left_ntt, stream);
    if (status != cudaSuccess) {
        return status;
    }
    status = qs_cuda_launch_ntt_forward(right, right_ntt, stream);
    if (status != cudaSuccess) {
        return status;
    }
    status = qs_cuda_launch_ntt_multiply(left_ntt, right_ntt, product_ntt, stream);
    if (status != cudaSuccess) {
        return status;
    }
    return qs_cuda_launch_ntt_inverse(product_ntt, output, stream);
}

cudaError_t qs_cuda_launch_poly_mul_batch(const int16_t *left, const int16_t *right,
                                          int16_t *output, int16_t *left_ntt,
                                          int16_t *right_ntt, int16_t *product_ntt,
                                          std::size_t batch_count, cudaStream_t stream)
{
    if (batch_count == 0U) return cudaSuccess;
    cudaError_t status = qs_cuda_launch_ntt_forward_batch(left, left_ntt, batch_count, stream);
    if (status != cudaSuccess) return status;
    status = qs_cuda_launch_ntt_forward_batch(right, right_ntt, batch_count, stream);
    if (status != cudaSuccess) return status;
    status = qs_cuda_launch_ntt_multiply_batch(left_ntt, right_ntt, product_ntt,
                                               batch_count, stream);
    if (status != cudaSuccess) return status;
    return qs_cuda_launch_ntt_inverse_batch(product_ntt, output, batch_count, stream);
}
