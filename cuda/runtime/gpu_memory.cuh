#ifndef QS_CUDA_GPU_MEMORY_CUH
#define QS_CUDA_GPU_MEMORY_CUH

#include <cuda_runtime.h>

#include <cstddef>

int qs_cuda_report(cudaError_t status, const char *operation);
int qs_cuda_allocate(void **pointer, std::size_t bytes);
int qs_cuda_release(void *pointer);
int qs_cuda_copy_to_device(void *device, const void *host, std::size_t bytes);
int qs_cuda_copy_to_host(void *host, const void *device, std::size_t bytes);
int qs_cuda_synchronize();

#endif
