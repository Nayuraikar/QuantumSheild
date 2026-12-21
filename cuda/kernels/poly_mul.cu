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
