# AWACS implementation status

## Implemented

- C ABI workload, configuration, policy, objective, launch-family and decision descriptors.
- Device-aware workload selection and capability validation for the existing fixed 128/256-thread mappings.
- Fixed and deterministic rule-based policies. The throughput rule uses chunk 16 for counts over 16; it is not presented as optimized.
- Opt-in AWACS forward/inverse and full polynomial-multiply host paths with consecutive chunk execution and reusable chunk-sized device scratch allocations.
- CUDA correctness test additions for selector validation and chunked forward, inverse and multiplication against existing batch outputs.
- Architecture and experiment protocol documentation.

## Validation and measurement status

CPU-only CMake configure/build and both CPU CTest tests passed. CMake reported CUDA compiler not found; `nvcc` is not present in the current environment, so CUDA sources and CUDA tests were not compiled or GPU-tested. No AWACS timing, speedup, profiler counter, or occupancy result is claimed. CPU validation does not compile the new CUDA code.

## Incomplete work and limits

- No separate compiled kernel geometry is registered; 128/256 threads and one polynomial per batch block remain fixed.
- Rule-based policy and fixed policy have the same mapping for count one and for batches not selected for chunking. The heuristic is a testable choice, not proof of workload adaptation benefit.
- Benchmark does not yet sweep/log AWACS policy and chunk configurations with separate kernel-sequence and end-to-end measurements. The existing direct launch timings cover only unchunked sequences; new host API intervals include allocation and copy costs. GPU benchmark integration remains necessary before research conclusions.
- Decision metadata is returned by selector calls but execution APIs currently do not provide a logging callback.
- Base multiplication is selected only inside the full polynomial multiplication sequence; no batched standalone base-multiply host API exists.
- CUDA sanitizer/memcheck and device limits beyond the checks currently used remain unverified on hardware.

## Next research steps

1. Compile with NVCC and run CUDA CTest and direct correctness executable.
2. Add benchmark cases that record selector decision metadata and sweep fixed/rule/chunk choices under identical input and timing boundaries.
3. Separate correctness checks from the measured public API interval, and add a device-resident benchmark seam for chunked kernel-sequence timing.
4. Collect repeated results on named GPU/toolkit/compiler revisions before considering a measured selector table.
5. Add any alternate launch geometry only as a separately named variant with complete correctness and device-specific measurements.

Example CUDA validation commands:

```sh
cmake -S . -B build-cuda -DQS_ENABLE_CUDA=ON -DBUILD_TESTING=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
./build-cuda/test_cuda
./build-cuda/qs_cuda_benchmark 20 100
compute-sanitizer --tool memcheck ./build-cuda/test_cuda
```
