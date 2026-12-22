#include "qs_math.h"
#include "qs_stage2.h"

#include <cuda_runtime.h>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <vector>

int main()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "Skipping CUDA Stage 2 test: no CUDA device available.\n");
        return 77;
    }

    constexpr std::size_t kChunk = 1U << 20; /* 1M elements per GPU launch */
    std::vector<int64_t> inputs(kChunk);
    std::vector<int32_t> outputs(kChunk);

    /* 1. Barrett exhaustive on GPU over [-67108863, 67108863] */
    for (int64_t base = QS_BARRETT_MIN_INPUT; base <= QS_BARRETT_MAX_INPUT; base += static_cast<int64_t>(kChunk)) {
        std::size_t n = 0;
        for (; n < kChunk && base + static_cast<int64_t>(n) <= QS_BARRETT_MAX_INPUT; ++n) {
            inputs[n] = base + static_cast<int64_t>(n);
        }
        if (qs_cuda_test_reductions_chunk(QS_RED_BARRETT, inputs.data(), outputs.data(), n) != 0) {
            std::fprintf(stderr, "CUDA Barrett launch failed\n");
            return 1;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const int32_t exp = qs_mod_reduce(inputs[i]);
            if (outputs[i] != exp) {
                std::fprintf(stderr, "CUDA Barrett mismatch at %" PRId64 ": got %d exp %d\n",
                             inputs[i], outputs[i], exp);
                return 1;
            }
        }
    }
    std::printf("CUDA Barrett exhaustive PASS: [%" PRId64 ", %" PRId64 "]\n",
                QS_BARRETT_MIN_INPUT, QS_BARRETT_MAX_INPUT);

    /* 2. Montgomery exhaustive on GPU over [0, 218169343] */
    constexpr uint64_t kRInv = 169ULL;
    for (uint64_t base = QS_MONT_MIN_INPUT; base <= QS_MONT_MAX_INPUT; base += kChunk) {
        std::size_t n = 0;
        for (; n < kChunk && base + n <= QS_MONT_MAX_INPUT; ++n) {
            inputs[n] = static_cast<int64_t>(base + n);
        }
        if (qs_cuda_test_reductions_chunk(QS_RED_MONTGOMERY, inputs.data(), outputs.data(), n) != 0) {
            std::fprintf(stderr, "CUDA Montgomery launch failed\n");
            return 1;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const uint64_t x = static_cast<uint64_t>(inputs[i]);
            const int32_t exp = static_cast<int32_t>((x * kRInv) % 3329ULL);
            if (outputs[i] != exp) {
                std::fprintf(stderr, "CUDA Montgomery mismatch at %" PRIu64 ": got %d exp %d\n",
                             x, outputs[i], exp);
                return 1;
            }
        }
    }
    std::printf("CUDA Montgomery exhaustive PASS: [%u, %u]\n",
                QS_MONT_MIN_INPUT, QS_MONT_MAX_INPUT);

    return 0;
}
