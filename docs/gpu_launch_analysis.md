# CUDA Launch Architecture Analysis

## Scope and method

This is a source-level audit of the current single-polynomial paths. Launch dimensions and sequence lengths below come from the kernel launch expressions and their callers. No achieved occupancy, memory throughput, or speedup is inferred: Nsight Compute counters are unavailable in the stated Kaggle environment, and this audit contains no new measurements. The reported compiler resource results are included as supplied.

## Existing kernel launch architecture

The transform uses a reduction copy followed by seven ordered stage launches. Each stage launches one block of 128 threads. Each thread owns one butterfly; `length` halves from 128 to 2 in the forward transform. The inverse starts with `length=2`, doubles through 128, then launches a separate scale kernel. Calls use the caller-provided stream; the public wrappers pass the default stream (`nullptr`). There are no explicit stream or device synchronizations between these launches. Same-stream ordering makes each stage observe the preceding stage's writes.

The complete polynomial product performs two forward transforms, one base multiplication, and one inverse transform: 8 + 8 + 1 + 9 = 26 launches. They are issued in order on the supplied stream. The launch helper checks enqueue errors with `cudaGetLastError`; this is not a completion wait. The benchmark records and synchronizes a CUDA event after the sequence when measuring it.

`dispatch.cu` allocates device buffers per API call and frees them after copies and launches. The `cudaMemcpy` wrappers are synchronous host API calls. In contrast, `cuda_benchmark.cu` allocates six device polynomial buffers once before timing loops and reuses them; its async copies and event synchronization bracket timing. The benchmark performs one polynomial or transform per launch sequence.

## Per-kernel launch configuration

| Kernel | Grid | Block | Threads/block | Blocks per launch | Launches: forward NTT | Launches: inverse NTT | Launches: full polynomial product |
|---|---:|---:|---:|---:|---:|---:|---:|
| `polynomial_kernel` (reduction) | `(1,1,1)` | `(256,1,1)` | 256 | 1 | 1 | 1 | 3 (one per each of two forward transforms and one inverse input) |
| `forward_stage_kernel` | `(1,1,1)` | `(128,1,1)` | 128 | 1 | 7 | 0 | 14 |
| `inverse_stage_kernel` | `(1,1,1)` | `(128,1,1)` | 128 | 1 | 0 | 7 | 7 |
| `inverse_scale_kernel` | `(1,1,1)` | `(256,1,1)` | 256 | 1 | 0 | 1 | 1 |
| `base_multiply_kernel` | `(1,1,1)` | `(128,1,1)` | 128 | 1 | 0 | 0 | 1 |

Total launch counts are therefore **8 forward**, **9 inverse**, and **26 full product**. The table describes the named transform/product paths, not the separate general modular-array API. `modular_kernel` uses `ceil(count/256)` blocks, 256 threads per block, and is not called by an NTT or polynomial product. `polynomial_kernel` is also used for polynomial add/subtract, one block of 256 threads.

| Launch / ordering behavior | Source evidence |
|---|---|
| NTT stage sequence | `ntt_basic.cu` and `intt.cu` enqueue each stage on the passed stream and check launch status; no explicit synchronization between stages. |
| Product sequence | `poly_mul.cu` invokes forward, forward, base multiply, inverse in sequence on the same stream. |
| Reduction | `qs_cuda_launch_poly_reduce` delegates to `polynomial_kernel`; launch is on the passed stream. |
| Host dispatch | `dispatch.cu` uses `cudaMemcpy` wrappers and per-call `cudaMalloc`/`cudaFree`; no direct synchronization call in dispatch. |
| Benchmark | `cuda_benchmark.cu` reuses buffers and calls `cudaEventSynchronize` on each stop event. |

## Workload parallelism analysis

- **NTT butterflies:** There are 128 independent butterflies at every stage: `256 / 2`. The stage thread mapping partitions those butterflies into `group` and `offset`; for length `L`, each group covers `L` butterflies. A stage's butterfly outputs are disjoint. The next stage depends on those results, which is why the current implementation uses separate ordered launches.
- **Coefficient-wise polynomial operation:** Reduction, add, and subtract each have 256 independent coefficient calculations. The current launch is one 256-thread block.
- **Base multiplication:** The 256-coefficient polynomial is viewed as 128 independent quadratic components. Each thread reads a pair from each operand and writes the corresponding pair in the result. The current launch is one 128-thread block. The quadratic formula and component-specific `gamma` must remain unchanged.
- **Single-polynomial device parallelism:** Each NTT stage and base multiply exposes 128 threads in one block, and coefficient operations expose 256 threads in one block. A single block can be resident on only one SM at a time; thus one polynomial cannot distribute its blocks across the GPU's SMs in this design. This establishes a source-level utilization ceiling, not achieved occupancy or a measured throughput limit. The reported register counts (14–32 per thread) and zero shared memory/spills do not establish occupancy by themselves.
- **Multiple polynomials:** Independent transforms or products can be assigned to separate blocks, and therefore can expose block-level parallelism across SMs. This requires a batched API/layout or a grid dimension for polynomial index. Merely placing current single-polynomial launches in a stream does not combine their blocks into one grid. Operations within one polynomial still require stage ordering, while separate polynomials are independent.

## Resource usage summary

| Kernel | Registers/thread | Shared memory | Spills |
|---|---:|---:|---:|
| Forward NTT stage | 26 | 0 B | 0 |
| Inverse NTT stage | 28 | 0 B | 0 |
| Inverse scaling | 14 | 0 B | 0 |
| Base multiplication | 32 | 0 B | 0 |

The reduction kernel resource figures were not included in the supplied compiler results. These static resource counts do not give achieved occupancy, cache behavior, memory throughput, or runtime. The per-operation allocation and copy costs in the dispatch API also sit outside the kernel launch sequence and can matter for short workloads; the benchmark's reusable allocations avoid repeated `cudaMalloc` within its timed loop.

## Bottlenecks and limitations visible in source

1. Transform stages and base multiplication each launch a single block, limiting each individual operation's block-level parallelism to one SM at a time.
2. A forward transform has eight launches; inverse has nine; full product has 26. The dependency boundaries between NTT stages require ordered launches in the current implementation, so launch overhead may be material for this small fixed-size workload. Its size relative to compute time is unmeasured here.
3. The stages reread and rewrite the 256 coefficient array across launches. Global-memory traffic is visible in source, but no bandwidth bottleneck can be claimed without counters or timings.
4. The dispatch API allocates and frees buffers for each operation. The benchmark instead reuses device buffers, so its kernel-sequence timing does not characterize the dispatch API's allocation/copy overhead.
5. Every thread computes modular powers for its twiddle in the forward, inverse, or base-multiply kernel. Whether this arithmetic is significant compared with other costs is not established by the source or supplied counters.

## Ranked optimisation opportunities (not implemented)

Ranking is by architectural opportunity and suitability for an experiment, not predicted speedup.

1. **A. Batched NTT — strongest opportunity when workloads contain independent polynomials.** Assign one polynomial per block and use a grid dimension for the batch. Keep each polynomial's seven stage launches ordered on one stream; different blocks may process separate polynomials in the same launch. Preserve the existing stage mapping, twiddle order, reduction, and inverse scaling. No cross-block synchronization should be introduced. Benefit depends on batch size and workload; measure it.
2. **B. Batched polynomial multiplication — strong opportunity for independent products.** Assign each product's component work to blocks (or a per-product block group) and run batched transform stages. Ensure each product has disjoint input/output regions and preserve quadratic base multiplication. Forward/product/inverse dependencies remain ordered within a stream. Independent products can be parallelized across blocks; do not rely on inter-block barriers inside an ordinary kernel.
3. **C. Alternative thread/block configurations — a useful low-risk experiment.** Try multiple blocks per polynomial stage by mapping global thread IDs to butterfly indices, or vary threads per block while covering exactly 128 butterflies. Since each current stage writes disjoint outputs, multiple blocks need no inter-block synchronization within that stage; the next stage must still launch later in the same stream. Check bounds and coverage for every stage length, and retain FIPS 203 ordering. Smaller blocks may create more scheduling units but do not automatically improve runtime; larger blocks or multiple blocks can also change resource and scheduling behavior. Measure configurations.
4. **E. Kernel fusion — potentially reduces launch count, with higher correctness risk.** Fuse coefficient reduction with the first transform stage where dataflow permits, or combine independent local work. Fusing adjacent NTT stages within a block would require all threads that consume prior-stage results to synchronize; `__syncthreads()` works only within a block. It is not safe to fuse stages across blocks without a valid global synchronization design. Preserve exact stage/twiddle order and inverse scale. Reduced launches may be offset by synchronization or resource costs, so benchmark and validate output exactly.
5. **D. Shared-memory NTT — plausible data-reuse experiment, least supported by current evidence.** A 256-coefficient polynomial can fit in shared memory, and one block could stage it there, but each stage still needs block-wide ordering. Load/store layout and barriers must preserve the exact butterfly and twiddle sequence, and final results must be written once. Shared memory is currently zero bytes; moving data there can reduce global accesses but adds barriers and shared-memory use. No traffic counters are available to show that global-memory traffic is the limiting cost. Keep this as a measured experiment after establishing a baseline.

All proposals preserve the current single-polynomial implementation and mathematical conventions unless separately reviewed and validated. The analysis does not propose modifying that implementation now.

## Proposed experimental plan

1. Keep a correctness baseline for forward NTT, inverse NTT, base multiplication, and complete product against the existing CPU/reference paths. Include edge and randomized coefficient vectors; verify exact coefficient equality and FIPS 203 conventions, twiddle ordering, and inverse scaling.
2. Measure current paths with buffers allocated before timing, reporting per-sequence kernel time and end-to-end time separately. Repeat enough times to report distributions. Record the GPU, compiler, runtime, launch configuration, and batch size. Keep the existing one-polynomial case as the baseline.
3. Sweep alternative stage block sizes and mappings while testing output equality after each change. Avoid adding tests to the implementation as part of this audit; this is a plan for a future experiment.
4. Add a separate batched prototype and sweep batch sizes, comparing throughput per polynomial and latency per batch. Use separate outputs per polynomial and same-stream stage ordering; test that changing batch size does not change results.
5. Prototype fusion and shared-memory variants independently so each result isolates one change. Check synchronization scope explicitly and inspect compiler resource usage. If hardware counters remain unavailable, report timing only and avoid claims about occupancy or memory bandwidth.
6. Select any follow-up design only from measured correctness-preserving results, including the dispatch API cost where relevant.

## Source evidence

Primary evidence is in `cuda/ntt/ntt_basic.cu` (forward mapping and seven launches), `cuda/ntt/intt.cu` (inverse stages and scale), `cuda/ntt/base_mul.cu` (128 component threads), `cuda/kernels/poly_mul.cu` (26-launch composition), `cuda/math/polynomial.cu` (reduction and coefficient launch geometry), `cuda/runtime/dispatch.cu` and `cuda/runtime/gpu_memory.cu` (allocation/copy behavior), `cuda/kernels/qs_cuda_kernels.cuh` (stream-bearing interfaces), and `benchmarks/cuda_benchmark.cu` (reused buffers and event timing).
