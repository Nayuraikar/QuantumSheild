#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

/* One independent canonical modular addition per input pair. */
__global__ void qs_modular_add_kernel(const int32_t *left, const int32_t *right,
                                      int32_t *output, std::size_t count)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        int32_t sum = (left[index] % 3329 + 3329) % 3329;
        sum += (right[index] % 3329 + 3329) % 3329;
        output[index] = sum % 3329;
    }
}
