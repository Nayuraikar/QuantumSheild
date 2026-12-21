#include <cuda_runtime.h>

#include <cstdio>

int main()
{
    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount: %s\n", cudaGetErrorString(status));
        return 1;
    }
    std::printf("CUDA devices: %d\n", count);
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, device);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "cudaGetDeviceProperties(%d): %s\n", device, cudaGetErrorString(status));
            return 1;
        }
        std::printf("[%d] %s, %zu MiB global memory, compute capability %d.%d\n",
                    device, properties.name,
                    properties.totalGlobalMem / (1024U * 1024U),
                    properties.major, properties.minor);
    }
    return count > 0 ? 0 : 2;
}
