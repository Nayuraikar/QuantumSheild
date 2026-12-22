#ifndef QS_CUDA_KERNELS_CUH
#define QS_CUDA_KERNELS_CUH

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

cudaError_t qs_cuda_launch_modular(const int64_t *left, const int64_t *right,
                                   int32_t *output, std::size_t count,
                                   int operation, cudaStream_t stream);
cudaError_t qs_cuda_launch_poly(const int16_t *left, const int16_t *right,
                                int16_t *output, int operation,
                                cudaStream_t stream);
cudaError_t qs_cuda_launch_poly_reduce(const int16_t *input, int16_t *output,
                                       cudaStream_t stream);
cudaError_t qs_cuda_launch_poly_add_batch(const int16_t *left, const int16_t *right,
                                          int16_t *output, std::size_t batch_count,
                                          cudaStream_t stream);
cudaError_t qs_cuda_launch_ntt_forward(const int16_t *input, int16_t *output,
                                       cudaStream_t stream);
cudaError_t qs_cuda_launch_ntt_inverse(const int16_t *input, int16_t *output,
                                       cudaStream_t stream);
cudaError_t qs_cuda_launch_ntt_forward_batch(const int16_t *input, int16_t *output,
                                             std::size_t batch_count,
                                             cudaStream_t stream);
cudaError_t qs_cuda_launch_ntt_inverse_batch(const int16_t *input, int16_t *output,
                                             std::size_t batch_count,
                                             cudaStream_t stream);
cudaError_t qs_cuda_launch_ntt_forward_multi(const int16_t*,int16_t*,std::size_t,std::size_t,cudaStream_t);
cudaError_t qs_cuda_launch_ntt_inverse_multi(const int16_t*,int16_t*,std::size_t,std::size_t,cudaStream_t);
cudaError_t qs_cuda_launch_ntt_multiply(const int16_t *left, const int16_t *right,
                                       int16_t *output, cudaStream_t stream);
cudaError_t qs_cuda_launch_ntt_multiply_batch(const int16_t *left, const int16_t *right,
                                              int16_t *output, std::size_t batch_count,
                                              cudaStream_t stream);
cudaError_t qs_cuda_launch_poly_mul(const int16_t *left, const int16_t *right,
                                    int16_t *output, int16_t *left_ntt,
                                    int16_t *right_ntt, int16_t *product_ntt,
                                    cudaStream_t stream);
cudaError_t qs_cuda_launch_poly_mul_batch(const int16_t *left, const int16_t *right,
                                          int16_t *output, int16_t *left_ntt,
                                          int16_t *right_ntt, int16_t *product_ntt,
                                          std::size_t batch_count, cudaStream_t stream);

#endif
