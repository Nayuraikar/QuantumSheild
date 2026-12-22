# AWACS experiment protocol

## Workloads and configurations

Use polynomial counts 1, 2, 3, 4, 8, 16, 17, 32 and 64 for forward NTT, inverse NTT and full polynomial multiplication. The implementation supports the current fixed mapping plus host chunk sizes that divide work consecutively; begin with chunk sizes 1, 3, 8, 16 and full batch when each is no larger than the workload. Include the last partial chunk. The rule policy selects chunk 16 only for throughput objective and count above 16; this is a hypothesis to test, not a chosen winner. Existing fixed APIs and fixed AWACS policy are distinct baselines; rule-based and explicit chunk configurations are additional arms.

## Timing boundaries

The existing benchmark uses warm-up and repetition counts (default 20 and 100), CPU host-clock batch timing, CUDA-event kernel-sequence timing for unchunked direct-launch paths, and host-clock public-API timing. Its direct kernel timing excludes H2D/D2H. Its public API timing includes allocations, copies, launches, result copy, and currently an adjacent correctness comparison; it must be labeled accordingly or correctness validation moved outside that interval before an AWACS API comparison. AWACS dispatch currently exposes only host APIs, so kernel sequence for chunked AWACS requires a follow-up benchmark seam around device-resident launchers. Do not report public API time as kernel-only.

For valid comparisons, use identical deterministic inputs and total polynomial count. Report config ID, policy/version, batch/chunk count, warmups, repetitions, CPU batch latency, GPU kernel-sequence latency where directly measured, GPU public API end-to-end latency, per-polynomial latency and throughput, each with mean/median/stddev/min/max/p95. Save raw observations. Interleave policy/configuration order where practical. Include selector overhead in host end-to-end time and optionally time selection itself separately.

## Correctness and metadata

Compare every output coefficient to the CPU reference for each sample/configuration. Cover zero/boundary and deterministic random signed inputs; forward, inverse, round-trip and full product; batch one and irregular counts; chunk one, equal, greater-than-count (default full), smaller-than-count, and partial tails. Record GPU model/device ID, compute capability, global memory where available, CUDA runtime and driver, compiler/toolkit/build flags, source revision, input seed, policy, objective, configuration ID, chunk, warmups and repetitions. Profiler values are omitted unless separately collected and versioned.

No results are included here because this environment has no `nvcc` executable and no CUDA run has been performed in this implementation cycle.
