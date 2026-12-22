# AWACS experiment protocol

## Experimental design

The CUDA benchmark now extends the existing `qs_cuda_benchmark` executable. It compares public AWACS calls under fixed explicit chunk, fixed default selection, and rule-based selection. Explicit fixed chunk configurations are 1, 2, 3, 4, 8, 16, 32 and 64 where the chunk is no greater than the batch. Workloads are 1, 2, 3, 4, 8, 16, 17, 32 and 64 polynomials for forward NTT, inverse NTT and full polynomial multiplication. All inputs are deterministic signed 16-bit coefficients generated from a fixed xorshift seed derived from operation-independent batch size.

Cases are shuffled with a fixed seed before execution to interleave the workload/configuration order reproducibly. The current rule-based policy is version 1 and retains the existing semantics: throughput batches above 16 select chunk 16; other cases select the full batch. The benchmark does not alter that heuristic.

## Timing boundaries

* `kernel_sequence`: CUDA events enclose the device-resident launch sequence for the entire batch, including all chunks and the final partial chunk. Device allocations and input initialization copies are outside this interval. Output verification copies and coefficient comparisons are outside this interval. The same default CUDA stream is used for each sequence.
* `public_api_end_to_end`: host wall time encloses one `qs_cuda_awacs_*` call. It includes selection, host dispatch, allocation/free, H2D and D2H copies, launches, and synchronous completion. Output correctness comparison occurs after the stop timestamp.
* `selector_latency`: host wall time encloses `qs_awacs_select_configuration` only. It measures one decision per hypothetical API invocation and is kept separate from kernel timing. For explicit chunk arms, the explicit override and its configuration validation occur in the API end-to-end timing, not in this selector-only metric.

Forward sequence: batched reduction plus seven forward stages, for every chunk. Inverse sequence: batched reduction, seven inverse stages and final scaling, for every chunk. Polynomial multiplication sequence: two complete batched forward transforms, batched quadratic base multiplication and one complete batched inverse transform, for every chunk. Stages are launched in the existing source order on stream 0.

## Statistics and metrics

Defaults are 20 warm-ups and 100 measured iterations; `--warmup` and `--iterations` configure them. Timing raw observations are written as one CSV row per observation and metric. Console output reports median and P95. Calculate mean, median, population standard deviation, minimum, maximum and P95 from each raw observation group using the same observations; this preserves exact source data for downstream analysis.

Batch throughput is `batch_size / latency_seconds`. Amortized per-polynomial latency is `batch_latency / batch_size`; it is not the execution latency of an independently submitted polynomial. Compare speedups only within the same operation, batch, metric and timing boundary. The fixed-default configuration is the full-batch baseline. The best measured valid explicit chunk is an experimental oracle for analysis only; do not feed its measurements into the rule selector and call that an independent policy improvement.

## Correctness and invalid configurations

Before timing a case, the public AWACS output is compared coefficient-by-coefficient with the CPU reference. The device-resident complete chunk sequence is separately copied out and checked against the same reference before timing begins. Product arrays use matching left/right offsets. Chunk loops use the actual tail size. Failed correctness cases are not timed as valid results. Existing selector and invalid-configuration tests remain the authority for rejecting oversized chunks; this benchmark only submits chunks no larger than their workload.

## Output and metadata

Each run creates a new `results/awacs-<UTC timestamp>-<pid>/observations.csv`; it refuses to overwrite an existing run directory. The stable CSV includes run/revision, operation, policy and version, selected configuration ID, batch/chunk, GPU/device ID/model/compute capability, CUDA runtime/driver, NVCC version, build-type field, warm-up/iteration counts, metric, raw observation, latency, throughput, amortized latency and validity. The source revision is embedded at CMake configure time when Git metadata is available. No generated run data should be committed.

The benchmark has not been run on a CUDA device in the current environment. Implementation is not experimental evidence that chunk 16 improves performance. See [the benchmark guide](awacs_benchmark_guide.md) for Kaggle commands.
