#include "qs_stage2.h"
#include "reductions.cuh"

#include <cuda_runtime.h>
#include <cstdio>

namespace {

__global__ void reduce_chunk_kernel(int mode, const int64_t *inputs,
                                    int32_t *outputs, std::size_t count)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int64_t x = inputs[idx];
    if (mode == QS_RED_MOD_Q) {
        outputs[idx] = qs_stage2::mod_q_reduce(x);
    } else if (mode == QS_RED_BARRETT) {
        outputs[idx] = qs_stage2::barrett_reduce(x);
    } else if (mode == QS_RED_MONTGOMERY) {
        outputs[idx] = qs_stage2::mont_reduce(static_cast<uint32_t>(x));
    }
}

} // namespace

extern "C" int qs_cuda_test_reductions_chunk(qs_reduction_mode_t mode,
                                             const int64_t *inputs,
                                             int32_t *outputs,
                                             size_t count)
{
    if (count == 0U) return 0;
    if (inputs == nullptr || outputs == nullptr) return -1;

    int64_t *d_in = nullptr;
    int32_t *d_out = nullptr;
    const std::size_t in_bytes = count * sizeof(int64_t);
    const std::size_t out_bytes = count * sizeof(int32_t);
    int status = 0;

    if (cudaMalloc(&d_in, in_bytes) != cudaSuccess ||
        cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
        status = -1;
        goto cleanup;
    }
    if (cudaMemcpy(d_in, inputs, in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        status = -1;
        goto cleanup;
    }
    {
        const unsigned int threads = 256U;
        const unsigned int blocks = static_cast<unsigned int>((count + threads - 1U) / threads);
        reduce_chunk_kernel<<<blocks, threads>>>(static_cast<int>(mode), d_in, d_out, count);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            status = -1;
            goto cleanup;
        }
    }
    if (cudaMemcpy(outputs, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        status = -1;
    }

cleanup:
    if (d_in) cudaFree(d_in);
    if (d_out) cudaFree(d_out);
    return status;
}
