#include "qs_cuda.h"
#include "qs_ntt.h"
#include "kernels/qs_cuda_kernels.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace {

bool check(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

struct DeviceBuffer {
    int16_t *pointer = nullptr;
    ~DeviceBuffer() { if (pointer != nullptr) cudaFree(pointer); }
    bool allocate(std::size_t bytes, const char *name)
    {
        return check(cudaMalloc(reinterpret_cast<void **>(&pointer), bytes), name);
    }
};

struct EventPair {
    cudaEvent_t start{};
    cudaEvent_t stop{};
    bool create()
    {
        return check(cudaEventCreate(&start), "cudaEventCreate start") &&
               check(cudaEventCreate(&stop), "cudaEventCreate stop");
    }
    ~EventPair()
    {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
    }
    bool begin() { return check(cudaEventRecord(start), "cudaEventRecord start"); }
    bool end(float &microseconds)
    {
        if (!check(cudaEventRecord(stop), "cudaEventRecord stop") ||
            !check(cudaEventSynchronize(stop), "cudaEventSynchronize")) return false;
        float milliseconds = 0.0F;
        if (!check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime")) return false;
        microseconds = milliseconds * 1000.0F;
        return true;
    }
};

bool equal(const qs_poly_t &left, const qs_poly_t &right, const char *operation)
{
    for (int index = 0; index < 256; ++index) {
        if (left.coefficients[index] != right.coefficients[index]) {
            std::fprintf(stderr, "%s mismatch at coefficient %d: %d != %d\n",
                         operation, index, left.coefficients[index], right.coefficients[index]);
            return false;
        }
    }
    return true;
}

} // namespace

int main()
{
    int count = 0;
    if (qs_cuda_device_count(&count) != 0 || count == 0) {
        std::fprintf(stderr, "A CUDA device is required for this benchmark.\n");
        return 2;
    }

    qs_poly_t left{};
    qs_poly_t right{};
    for (int index = 0; index < 256; ++index) {
        left.coefficients[index] = static_cast<int16_t>((index * 19 + 7) % 3329);
        right.coefficients[index] = static_cast<int16_t>((index * 31 + 3) % 3329);
    }
    qs_poly_t cpu_ntt_output{};
    qs_poly_t cpu_poly_output{};
    auto cpu_start = std::chrono::steady_clock::now();
    if (qs_ntt_forward(&left, &cpu_ntt_output) != 0) return 1;
    auto cpu_stop = std::chrono::steady_clock::now();
    const double cpu_ntt_us = std::chrono::duration<double, std::micro>(cpu_stop - cpu_start).count();
    cpu_start = std::chrono::steady_clock::now();
    if (qs_poly_mul(&left, &right, &cpu_poly_output) != 0) return 1;
    cpu_stop = std::chrono::steady_clock::now();
    const double cpu_poly_us = std::chrono::duration<double, std::micro>(cpu_stop - cpu_start).count();

    DeviceBuffer device_left;
    DeviceBuffer device_right;
    DeviceBuffer device_output;
    DeviceBuffer left_ntt;
    DeviceBuffer right_ntt;
    DeviceBuffer product_ntt;
    const std::size_t bytes = sizeof(qs_poly_t);
    if (!device_left.allocate(bytes, "cudaMalloc left") ||
        !device_right.allocate(bytes, "cudaMalloc right") ||
        !device_output.allocate(bytes, "cudaMalloc output") ||
        !left_ntt.allocate(bytes, "cudaMalloc left NTT") ||
        !right_ntt.allocate(bytes, "cudaMalloc right NTT") ||
        !product_ntt.allocate(bytes, "cudaMalloc product NTT")) return 1;
    EventPair events;
    if (!events.create()) return 1;

    float ntt_h2d_us = 0.0F;
    float ntt_kernel_us = 0.0F;
    float ntt_d2h_us = 0.0F;
    qs_poly_t gpu_ntt_output{};
    auto end_to_end_start = std::chrono::steady_clock::now();
    if (!events.begin() ||
        !check(cudaMemcpyAsync(device_left.pointer, &left, bytes, cudaMemcpyHostToDevice), "NTT H2D") ||
        !events.end(ntt_h2d_us)) return 1;
    if (!events.begin() ||
        !check(qs_cuda_launch_ntt_forward(device_left.pointer, device_output.pointer, nullptr),
               "NTT kernel launch") || !events.end(ntt_kernel_us)) return 1;
    if (!events.begin() ||
        !check(cudaMemcpyAsync(&gpu_ntt_output, device_output.pointer, bytes,
                               cudaMemcpyDeviceToHost), "NTT D2H") ||
        !events.end(ntt_d2h_us)) return 1;
    const double ntt_e2e_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - end_to_end_start).count();
    if (!equal(cpu_ntt_output, gpu_ntt_output, "forward NTT")) return 1;

    float poly_h2d_us = 0.0F;
    float poly_kernel_us = 0.0F;
    float poly_d2h_us = 0.0F;
    qs_poly_t gpu_poly_output{};
    end_to_end_start = std::chrono::steady_clock::now();
    if (!events.begin() ||
        !check(cudaMemcpyAsync(device_left.pointer, &left, bytes, cudaMemcpyHostToDevice), "poly H2D left") ||
        !check(cudaMemcpyAsync(device_right.pointer, &right, bytes, cudaMemcpyHostToDevice), "poly H2D right") ||
        !events.end(poly_h2d_us)) return 1;
    if (!events.begin() ||
        !check(qs_cuda_launch_poly_mul(device_left.pointer, device_right.pointer,
            device_output.pointer, left_ntt.pointer, right_ntt.pointer,
            product_ntt.pointer, nullptr), "polynomial kernel sequence") ||
        !events.end(poly_kernel_us)) return 1;
    if (!events.begin() ||
        !check(cudaMemcpyAsync(&gpu_poly_output, device_output.pointer, bytes,
                               cudaMemcpyDeviceToHost), "polynomial D2H") ||
        !events.end(poly_d2h_us)) return 1;
    const double poly_e2e_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - end_to_end_start).count();
    if (!equal(cpu_poly_output, gpu_poly_output, "polynomial multiplication")) return 1;

    std::printf("CPU NTT: %.3f us\nGPU NTT: H2D %.3f us, kernels %.3f us, D2H %.3f us, end-to-end %.3f us\n",
                cpu_ntt_us, ntt_h2d_us, ntt_kernel_us, ntt_d2h_us, ntt_e2e_us);
    std::printf("CPU polynomial multiply: %.3f us\nGPU polynomial multiply: H2D %.3f us, kernels %.3f us, D2H %.3f us, end-to-end %.3f us\n",
                cpu_poly_us, poly_h2d_us, poly_kernel_us, poly_d2h_us, poly_e2e_us);
    std::puts("Single measured sample; collect repeated Kaggle runs and report the environment before drawing performance conclusions.");
    return 0;
}
