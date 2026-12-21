#include "gpu_memory.cuh"

#include <cstdio>

int qs_cuda_report(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) {
        return 0;
    }
    std::fprintf(stderr, "QuantumShield CUDA error in %s: %s\n",
                 operation, cudaGetErrorString(status));
    return -1;
}

int qs_cuda_allocate(void **pointer, std::size_t bytes)
{
    return qs_cuda_report(cudaMalloc(pointer, bytes), "cudaMalloc");
}

int qs_cuda_release(void *pointer)
{
    return pointer == nullptr ? 0 : qs_cuda_report(cudaFree(pointer), "cudaFree");
}

int qs_cuda_copy_to_device(void *device, const void *host, std::size_t bytes)
{
    return qs_cuda_report(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice),
                          "host-to-device copy");
}

int qs_cuda_copy_to_host(void *host, const void *device, std::size_t bytes)
{
    return qs_cuda_report(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost),
                          "device-to-host copy");
}

int qs_cuda_synchronize()
{
    return qs_cuda_report(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}
