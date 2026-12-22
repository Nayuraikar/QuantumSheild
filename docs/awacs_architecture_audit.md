# AWACS Phase 1: CUDA Configuration Architecture Audit

## Scope and evidence

This is a source-level audit of the CUDA paths present in the repository. It proposes selector architecture but does not implement a selector, change kernels, or report new measurements. No profiler counters or occupancy measurements are inferred. The current repository has separate single-polynomial and batched APIs; where their kernel geometries differ, both are described.

## Existing execution architecture

### Forward NTT

`qs_cuda_launch_ntt_forward` first calls the coefficient reduction launcher and then enqueues seven stage kernels in increasing FIPS 203 stage order: lengths 128, 64, 32, 16, 8, 4, 2. Each stage is `<<<1,128>>>`. Thread `t` owns butterfly `t`: `group=t/length`, `offset=t%length`, `start=2*length*group`, and the pair is `start+offset` and `start+offset+length`. The twiddle index is the stage base plus group. Each thread writes its own pair; no two threads in a stage write the same coefficient. A later launch in the same stream orders after the earlier stage.

The batch version has the same seven stage/twiddle mappings and one polynomial per block (`grid.x=batch_count`, block 128). Its reduction is a separate launch with one block per polynomial and 256 threads. Thus single forward is reduction (one 256-thread block) plus seven 128-thread stage launches; batch forward uses the corresponding grid of per-polynomial blocks.

### Inverse NTT

The inverse launcher reduces first, then launches seven stages with lengths 2, 4, 8, 16, 32, 64, 128 and descending twiddle indices. Each stage uses one 128-thread block for one polynomial, with the same thread-to-butterfly ownership formula. A final `<<<1,256>>>` scale kernel multiplies all coefficients by 3303. The batch kernels use one polynomial per block: 256 threads for reduction and scaling and 128 for each stage. Stage order and final scaling must remain ordered in the stream.

### Quadratic base multiplication

The single base-multiply kernel launches `<<<1,128>>>`. Thread `component` owns adjacent coefficients `2*component` and `2*component+1`, calculates the component-specific gamma and the two unchanged quadratic-product outputs. The batch kernel uses `grid.x=batch_count`, block 128, and the same component mapping within each polynomial. Components write disjoint pairs. This is one base-multiply launch for either API.

### Full polynomial multiplication

Single multiplication enqueues forward NTT(left), forward NTT(right), base multiplication, and inverse NTT(product), all on the supplied stream. With current component launchers, that is 8 + 8 + 1 + 9 = 26 kernel launches. The batch path invokes the batched forms in the same dependency order and also has 26 launches, with each launch covering all polynomials in its grid. The batch implementation needs five batch-sized device buffers at dispatch level: left, right, output/product, left NTT, and right NTT. It passes the output allocation as the inverse input/output product buffer; the inverse reduction is elementwise and supports that exact in-place use. Do not generalize this aliasing to other buffers without checking read/write dependencies.

### Geometry, mapping, and storage

Single NTT and base multiplication are single-block kernels. Single coefficient reduction/scale and polynomial add/subtract use 256-thread blocks; the general modular-array kernel uses 256 threads and `ceil(count/256)` blocks. Batched NTT and base multiplication use one block per polynomial, with block size 256 for coefficient-wise reduction/scale and 128 for butterflies/components. The batch grid is one-dimensional and equals `batch_count`; each polynomial is a contiguous 256-element `int16_t` segment at `polynomial*256`. Public batch APIs take contiguous `qs_poly_t` arrays. There is no current multiple-polynomials-per-block mapping: a block’s `blockIdx.x` selects exactly one polynomial.

Device scratch is allocated per public dispatch call with `cudaMalloc`; transform APIs allocate input and output, and product APIs allocate the input(s), output and intermediates. The public host APIs copy inputs to device, enqueue work, copy results back, then release buffers. The benchmark separately allocates and reuses device buffers across iterations. No shared-memory staging is used in the audited NTT/base-multiply paths; this audit does not propose it as a configuration dimension.

### Streams and synchronization

Internal launch functions accept `cudaStream_t`; dispatch and benchmark calls currently pass `nullptr` (the default stream). Launches in each sequence are issued on that stream, and stream ordering provides dependencies between stages and between operands/product phases. Launch helpers call `cudaGetLastError` to report enqueue/configuration errors; that is not a completion wait. The public dispatch path uses synchronous `cudaMemcpy` wrappers for copies, which provide host-visible completion around the result path; it does not explicitly call `qs_cuda_synchronize`. The benchmark uses CUDA events and synchronizes each stop event before reading elapsed time. No multi-stream policy is exposed by the public API or benchmark.

## Configuration candidates and legality

“Currently configurable” below means exposed as a runtime choice in current source. Existing launch constants and batch count are fixed by implementation/API; merely selecting a number in host code cannot change a kernel’s hard-coded `threadIdx` mapping.

| Candidate | Applies to | Current status | Safe variation and required change | Validation required |
|---|---|---|---|---|
| Threads per block | Forward/inverse stage, reduce/scale, base multiply | Fixed at 128 for butterfly/component kernels and 256 for coefficient kernels; no config argument | Changing launch size alone is invalid: kernels index solely by `threadIdx.x`, and the single kernels have no bounds guard. Fewer threads omit work; more threads access beyond the 128 butterflies/256 coefficients. Supporting other sizes requires kernel changes such as a global thread index, explicit bounds, and coverage. Candidate legal sizes must cover exact work and respect device limits. For current one-block mapping, exact 128 or 256 is required. | Compare every coefficient against CPU reference; include all stage lengths and edge inputs; check no missing/duplicate writes, launch errors, and single/batch equivalence. |
| Polynomials per block | Batched transform/base multiply | Fixed at one polynomial per block | Not a launch-only parameter. Kernels derive polynomial solely from `blockIdx.x`; making one block own several polynomials needs new indexing and enough threads (or looped ownership), plus bounds for a partial group. It is mathematically valid only with disjoint coefficient ownership and preserved per-polynomial stage order. | Test batch counts below/equal/above grouping size, especially tails, plus per-polynomial CPU equality and independence under reordered inputs. |
| Blocks per grid | Batched kernels | `grid.x=batch_count`; effectively determined by workload, not independently tunable | Fewer blocks than batch count silently leave polynomials unprocessed; more blocks are guarded by `polynomial>=batch_count` and are safe but wasted. A useful smaller grid needs a different mapping (e.g. several polynomials/block) or a chunked host sequence. Grid/device limits must be checked. | Test zero, one, irregular and large batch counts; verify full output coverage and launch-bound checks. |
| Batch chunk size | Batched NTT/product | No chunk parameter; public API submits full batch; benchmark has fixed test sizes 1,2,3,4,8,16,17,32,64 | Can be introduced at host dispatch by slicing contiguous arrays into chunks while keeping existing kernels; mathematically valid because polynomials are independent. It adds repeated launch sequences and possibly transfers. Chunk boundaries must not change pairing of left/right products. Direct kernel launches need offsets or pointer adjustment; existing launchers can receive offset pointers if each chunk is contiguous. Memory allocation can remain full-batch or be bounded to chunk size, depending on API design. | Compare chunked and unchunked outputs, including non-divisible tails and chunk sizes 1 and greater than batch; benchmark same total work and report latency and throughput separately. |
| Kernel-specific launch configurations | Each kernel family | No descriptor or runtime choice; hard-coded launch statements | Valid future choice, but each kernel family needs an explicitly supported mapping. Reduction/scale’s 256 coefficient items and stage/component’s 128 work items are distinct domains. A single global “threads” setting cannot be applied safely to all. Any altered mapping must preserve one-writer-per-output and stage launch ordering. | Validate each selected kernel family and all compositions (forward, inverse, base multiply, full product); test supported and rejected configurations. |
| Workload-dependent selection | Whole operation / batch | Not present | Host-side choice among already implemented legal variants (initially fixed current launches and chunk sizes) is operationally safe. Selecting unsupported geometry is not. Workload facts can include operation, batch count, available input/output layout, and device limits. Until alternate variants exist, selecting the fixed configuration is the only truthful kernel-geometry decision. | Run correctness for every selector output; test deterministic decision/replay and compare chosen vs fixed baseline with identical inputs, transfers, and timing boundaries. |

Single-polynomial entry points cannot obtain more independent blocks by changing grid size: their kernels have no polynomial/grid offset and are written for one polynomial. Conversely, the existing batch kernels already expose independent blocks across polynomials, but retain the strict one-polynomial-per-block mapping. The stage’s butterfly-to-pair formula is a dependency-bearing invariant; changing stage grouping or arithmetic is outside AWACS configuration selection.

## Proposed AWACS architecture

Keep the selector in the host orchestration layer and preserve the existing public APIs. A future internal API can pass an immutable workload and return a validated configuration before dispatch. Example conceptual C++ types (proposal only):

```cpp
enum class Operation { ForwardNtt, InverseNtt, BaseMultiply, PolynomialMultiply };
enum class Variant { ExistingSingle, ExistingBatch };

struct WorkloadDescriptor {
    Operation operation;
    std::size_t polynomial_count;
    std::size_t batch_count;
    std::size_t coefficient_count; // 256 for current polynomial representation
    int device_id;
    // Optional future facts: memory budget, input residency, latency/throughput goal.
};

struct ConfigurationDescriptor {
    Variant variant;
    unsigned threads_per_block; // descriptive/validated against kernel family
    std::size_t polynomials_per_block;
    std::size_t batch_chunk_size;
    // Record explicit per-kernel geometry where variants differ.
    const char *configuration_id;
};

bool select_configuration(const WorkloadDescriptor &workload,
                          ConfigurationDescriptor &configuration);
```

The final API should avoid an unchecked generic thread count: use a kernel-family-specific descriptor or an enum naming a compiled, validated launch variant. Selector output must be checked against a capability table before any launch. Configuration IDs and selector version/rule ID should be emitted with benchmark records.

1. **Fixed-configuration baseline:** explicit policy that selects current mappings: one 128-thread block for single butterfly/component kernels, 256-thread coefficient kernels, and one 128/256-thread block per polynomial for batch work. Use the existing one-polynomial and batch APIs as separate baselines. This gives a reproducible non-adaptive reference.
2. **Rule-based baseline:** initially select only among implemented strategies. Example rules: use the existing single API for count one; use the current batch API for multiple independent polynomials; optionally choose a supported host-side batch chunk after chunking exists and has passed correctness. Rules should be simple, versioned, logged, and must not imply measured optimality. Before variants/chunking exist, this baseline may resolve to the fixed policy for all cases.
3. **Future measurement-guided selector:** construct a candidate table from configurations that have passed correctness on the target device and whose measurements were collected under the same benchmark protocol. Select by an explicit objective (latency for one request or throughput for a batch), with workload/device keys and a conservative fallback to fixed policy for missing/stale data. Store raw observations, dispersion, compiler/runtime/device metadata, source revision, and config ID. No profiler metric is required for this design; if later used, record only actual collected counters and their tooling/version.

## Fair experimental methodology

The current benchmark already has warm-up and iteration arguments (default 20 and 100), device/runtime metadata, CPU host-clock timings, event-timed GPU intervals, and summaries (mean, median, standard deviation, min, max, p95 for single paths; batch reporting includes mean/median/stddev/p95 and derived per-polynomial median/throughput). It correctness-checks results against CPU references. For single forward NTT and single polynomial multiply, it separately records H2D, kernel-sequence, D2H, and host end-to-end intervals. Its “kernel sequence” is the complete sequence (eight launches for forward; 26 for full multiplication), not an individual kernel timing. Buffers are allocated before those measurements.

For batch paths, the benchmark loops over the fixed batch list above. It reports CPU batch end-to-end, GPU public-API end-to-end, and event-timed kernel sequence, with derived per-polynomial median and throughput. In the direct kernel timing section, input H2D is event-timed separately but that value is overwritten by the subsequent kernel event result and is not reported; D2H is synchronous and outside the reported kernel interval. Public API end-to-end includes dispatch allocation, transfers, launches, and result copy. The public API timing also performs a full CPU comparison after the call, so its host interval includes correctness-check work as currently written; this should be accounted for when interpreting it. Do not label it pure transfer/dispatch latency.

Fair selector evaluation should:

- Use identical inputs, total polynomial count, arithmetic, correctness requirements, device, build flags, and warm-up/repetition policy for each policy.
- Compare fixed and selector policies on the same operation and workload. Report kernel-sequence latency and end-to-end latency separately; distinguish batch latency from per-polynomial derived values.
- Include selector overhead in end-to-end measurements, and measure/report it separately if useful. Do not add selection overhead to the kernel-only interval without labeling it.
- Interleave or randomize policy order to reduce systematic clock/thermal/order bias; record all raw samples and summarize with the same statistics.
- Keep device allocations and host transfer treatment consistent per comparison. State whether the configuration is selected once per batch or repeatedly per call.
- Verify outputs before accepting timing samples, and log configuration ID, rule/database version, batch/chunk size, GPU/device/runtime/driver, compiler/build flags, warm-up, repetitions, and source revision.
- Avoid claiming profiler/occupancy gains from launch geometry alone. Benchmark results are needed to establish performance; profiler counters require separate actual collection.

## Correctness validation strategy

Before enabling any new configuration, retain the CPU implementation as the independent reference. Cover forward and inverse NTT separately and as round trips, quadratic base multiplication with NTT-domain inputs, and full negacyclic multiplication. Exercise zero, boundary signed coefficients, random full-range `int16_t` inputs, batch size one (single/batch equivalence), irregular batch sizes, and chunk tails. For every geometry, verify all 256 output coefficients for every polynomial, guard against out-of-range accesses, check CUDA launch and completion errors, and repeat with distinct per-polynomial values to expose indexing mixups. Add sanitizer/memcheck runs where available for new indexing changes. Preserve exact FIPS stage/twiddle order, canonical modular results, inverse factor, and quadratic component pairing. A selector must reject unsupported descriptors and produce deterministic choices for identical inputs and policy state.

Existing `tests/test_cuda.cu` already compares single and batched transforms/products with CPU references, covers batch counts 1,2,3,4,8,16,17,32,64, and checks a batch-one comparison. Geometry changes require extending that coverage to all newly supported values; existing tests do not certify unimplemented block geometries.

## Risks and limitations

- A launch parameter is not independent of kernel indexing. In particular, the current kernels assume exact block sizes and a fixed `blockIdx.x`-to-polynomial mapping.
- A rule may merely encode an untested guess. It must be called a baseline policy until measured under the target workload.
- Chunking can reduce peak temporary allocation but repeats stage launches and may increase launch overhead; direction and magnitude are unmeasured.
- The benchmark’s host API interval includes correctness comparison, and direct batch kernel timing excludes H2D/D2H. Keep metric labels precise or adjust benchmark infrastructure in a later, separately scoped change.
- The fixed batch list and tested sizes are not a universal device limit. Grid and allocation limits should be validated for future larger requests.
- Device, toolkit, compiler and clock conditions affect results. No performance or occupancy conclusion follows from this audit.
- The public host APIs do not expose streams or persistent device buffers; optimizing those costs would require API/orchestration work beyond selecting the current kernel launch dimensions.

## Recommended implementation sequence

1. Keep this audit as the design record; preserve current arithmetic and APIs.
2. Define typed workload/configuration descriptors and a capability validator, initially returning only the current fixed mappings.
3. Add selector logging and benchmark labels without changing kernel execution; confirm the fixed policy reproduces baseline outputs and timing boundaries.
4. Implement host-side batch chunking as a distinct, tested capability using existing kernels and contiguous offsets; measure it against full-batch execution.
5. Only then add separately named kernel variants for alternate block mappings, each with its own correctness coverage and capability entry.
6. Establish fixed and rule-based comparisons with raw repeated measurements; populate a measurement-guided table only from collected data.
7. Re-evaluate selector overhead, fallback behavior, reproducibility and fairness before making workload-adaptation claims.

## Files inspected

- `cuda/ntt/ntt_basic.cu`
- `cuda/ntt/intt.cu`
- `cuda/ntt/base_mul.cu`
- `cuda/kernels/poly_mul.cu`
- `cuda/kernels/qs_cuda_kernels.cuh`
- `cuda/runtime/dispatch.cu`
- `cuda/runtime/gpu_memory.cu`
- `include/qs_cuda.h`
- `benchmarks/cuda_benchmark.cu`
- `tests/test_cuda.cu`
- `docs/architecture.md`
- `docs/experimental_methodology.md`
- `docs/algorithm_design.md`
- `README.md`

The only file created for this audit is `docs/awacs_architecture_audit.md`. No existing source file was modified.
