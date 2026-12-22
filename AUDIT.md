# QuantumShield repository audit

Audit date: 2026-12-22 (local date supplied by environment)

Scope: initial source/repository inspection, then follow-up implementation and validation of the matrix-vector benchmark requested after the audit. Existing user changes and Git history were preserved. Build directories and generated CSV were placed under `/private/tmp`.

## Repository map

### Folders and main files

| Path | Contents |
| --- | --- |
| `src/math/` | Portable C modular arithmetic and polynomial add/subtract/multiply. |
| `src/ntt/` | Portable C forward/inverse NTT and quadratic base multiplication. |
| `src/math/qs_matvec.c`, `include/qs_matvec.h` | Seeded benchmark input generation and serial/OpenMP matrix-vector execution. |
| `src/math/qs_matvec_mpi.c`, `tests/test_matvec_mpi.c` | Optional MPI scatter/compute/gather and serial-equivalence tests. |
| `include/` | Public C types, parameters, math, polynomial, NTT, and CUDA/AWACS interfaces. |
| `cuda/math/`, `cuda/ntt/`, `cuda/kernels/` | CUDA modular/polynomial kernels, NTT, base multiplication, and product composition. |
| `cuda/runtime/` | CUDA allocation/dispatch, device information, and AWACS policy code. |
| `tests/` | C arithmetic and polynomial/NTT tests; CUDA test source. |
| `benchmarks/` | CUDA AWACS benchmark source. No CSV results were found in this checkout. |
| `benchmarks/matvec_benchmark.c` | CPU serial/OpenMP matrix-vector benchmark, writing raw observations to the requested path. |
| `docs/` | Architecture, algorithm, ML-KEM scope, AWACS and measurement documentation. |
| `tools/` | Kaggle setup/clone shell scripts and a Python environment diagnostic. |
| `experiments/` | Empty `configurations/`, `results/`, `scripts/`, and `notebooks/` directories. |
| `scheduler/`, `examples/` | Empty directories. |

Main build files are `CMakeLists.txt` and `Makefile`; project scope is described in `README.md`.

### Languages

- C11: all portable CPU implementation and CPU tests (`src/`, most of `tests/`).
- CUDA C++: `.cu` files under `cuda/`, `benchmarks/cuda_benchmark.cu`, and `tests/test_cuda.cu`; CUDA headers use C++ constructs as well.
- Shell: `tools/environment_check.sh` reports compiler, MPI, CPU, and GPU availability.
- Shell: `tools/*.sh` and `Makefile` recipes.
- Markdown/CMake: documentation and build configuration.

### Git state

- Branch: `main`, at `7e4cd92` (`Implement AWACS performance benchmark framework`).
- Tracked changes: modified `cuda/kernels/qs_cuda_kernels.cuh`, `cuda/ntt/ntt_basic.cu`, `include/qs_cuda.h`.
- Untracked files: `docs/awacs_architecture_audit.md`, `docs/gpu_launch_analysis.md`.
- Local `HEAD` and the cached `origin/main` tracking ref have zero commits of divergence (`git rev-list --left-right --count HEAD...origin/main` returned `0 0`). This is not a live GitHub comparison: the remote was not contacted, so movement on GitHub since the tracking ref was last updated is unverified.
- Remote configured as `https://github.com/Nayuraikar/QuantumSheild.git`.

## Capability status

`DONE` means a substantial working implementation is present and locally verified where possible. `PARTIAL` means only a subset/prototype is present. `STUB` means mostly scaffolding or a narrow placeholder. `MISSING` means no implementation was found.

| Capability | Status | Evidence and limits |
| --- | --- | --- |
| Serial C arithmetic and NTT | **DONE** | `src/math/qs_math.c`, `src/math/qs_poly.c`, `src/ntt/qs_ntt.c`; tests in `tests/test_math.c` and `tests/test_poly_ntt.c` passed. Includes modular operations, polynomial operations, NTT/inverse, base multiplication, and negacyclic product. This is an arithmetic foundation, not a complete KEM. |
| CUDA kernels | **PARTIAL** | Implementations in `cuda/math/`, `cuda/ntt/`, `cuda/kernels/`, and dispatch in `cuda/runtime/`. Not compiled or run here: CMake reported no CUDA compiler. Correctness on NVIDIA hardware remains unverified. |
| Batching | **PARTIAL** | CUDA batched NTT and polynomial multiplication APIs/kernels in `cuda/ntt/ntt_basic.cu`, `cuda/ntt/intt.cu`, `cuda/ntt/base_mul.cu`, `cuda/kernels/poly_mul.cu`, and chunk dispatch in `cuda/runtime/dispatch.cu`. No CPU batch API was found; GPU batch paths are unverified on this Mac. |
| OpenMP | **DONE (workload scope)** | Optional key-parallel implementation in `src/math/qs_matvec.c`; output checked against serial NTT for 1, 2, 4, and 8 threads. AppleClang found the already-installed Homebrew OpenMP runtime. This does not cover broader ML-KEM or CUDA work. |
| MPI | **DONE (workload scope)** | `src/math/qs_matvec_mpi.c` has rank 0 generate seeded keys, uneven `MPI_Scatterv`, local serial NTT computation, and `MPI_Gatherv`. `tests/test_matvec_mpi.c` passed under 1, 2, and 4 ranks, including more ranks than keys. |
| OpenACC | **MISSING** | No OpenACC directives, headers, or build configuration found. |
| MPI+CUDA | **MISSING** | Neither MPI implementation nor their integration is present. |
| Matrix-vector `t = A·s + e` | **DONE (benchmark workload)** | `include/qs_matvec.h` and `src/math/qs_matvec.c` implement `k=2,3,4` over independent keys, using the existing NTT polynomial multiply/add path and deterministic seeded residues. `qs_matvec_schoolbook` is the direct negacyclic reference. The generator is explicitly not secure sampling and this is not a full ML-KEM implementation. |
| Full ML-KEM keygen, encapsulation, decapsulation | **MISSING** | No KEM API, SHA3/SHAKE, sampling, encoding/compression, ciphertext processing, or KEM flow found. `README.md` explicitly says no complete ML-KEM pipeline. |
| AWACS | **PARTIAL** | A host-side fixed/rule-based selector and chunking wrappers exist in `cuda/runtime/awacs.cu`, `cuda/runtime/dispatch.cu`, and `include/qs_cuda.h`. Only one launch geometry is registered; the throughput rule uses a fixed chunk of 16 for batches above 16. It is not an evaluated adaptive optimizer. CUDA code has not been locally built/run here. |
| Tests | **PARTIAL** | Three CPU CTest tests pass locally, including `tests/test_matvec.c` comparisons for k=2,3,4 and OpenMP thread counts. CUDA tests exist in `tests/test_cuda.cu` but could not be built/run here. No full KEM tests exist because the KEM is missing. |
| Benchmarks | **PARTIAL** | `benchmarks/matvec_benchmark.c` sweeps 1, 16, 64, 256, 1024, and 4096 keys for `k=2,3,4`. A four-rank run produced 4,320 raw rows at `/private/tmp/qs-mpi-matvec-r4-final.csv`, with slowest-rank MPI total/compute/communication metrics. CUDA rows were not produced on this Mac. |

## What built and ran on this Mac

Command used:

```sh
cmake -S . -B /private/tmp/qs-audit-build -DQS_ENABLE_CUDA=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /private/tmp/qs-audit-build --parallel
ctest --test-dir /private/tmp/qs-audit-build --output-on-failure
```

**Ran and passed:** AppleClang C11 builds with and without OpenMP. All three CPU tests passed in both configurations: `math_arithmetic`, `polynomial_and_ntt`, and `matrix_vector_ntt_vs_schoolbook` (3/3). A clean configure without specifying `CMAKE_BUILD_TYPE` produced `Release` in `CMakeCache.txt`.

**Exists but could not run here:** CUDA library, CUDA test, device-info utility, and CUDA benchmark. Configure output said `Looking for a CUDA compiler - NOTFOUND`; CMake then built CPU components only. This is a toolchain limitation on this Mac; CUDA correctness also requires an NVIDIA runtime/device, and cannot be established from source inspection or a successful compile alone.

The benchmark run used AppleClang 21.0.0.21000401, `Release`, and flags `-O3 -DNDEBUG -Xclang -fopenmp -Wall -Wextra -Wpedantic -Wconversion -Wshadow`. Its recorded Git revision is `7e4cd92`, with `git_dirty=true`; the source changes in this run were not committed. The generated CSV lives outside the repository at `/private/tmp/qs-matvec-observations.csv` and contains a header plus 450 raw observations (3 k values × 5 methods/thread configurations × 30 repeats).

Observed median/P95 milliseconds from this one Mac run:

| k | Serial NTT median / P95 | OpenMP 1 thread | OpenMP 2 threads | OpenMP 4 threads | OpenMP 8 threads |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 2.256 / 3.543 | 1.992 / 2.010 | 1.016 / 1.029 | 0.539 / 0.595 | 0.475 / 0.502 |
| 3 | 4.493 / 4.546 | 4.495 / 4.568 | 2.281 / 2.329 | 1.195 / 1.203 | 0.983 / 1.009 |
| 4 | 8.058 / 8.701 | 8.015 / 8.202 | 4.056 / 4.092 | 2.115 / 2.145 | 1.700 / 1.724 |

These are observations from one local machine and one fixed workload of 16 independent inputs per k. They are not a general performance claim.

## Benchmark findings

### Build type

CPU single-configuration builds now default to `Release` when `CMAKE_BUILD_TYPE` is empty. The CPU benchmark records build type, compiler, configured flags, and Git revision. The existing CUDA benchmark still depends on its CMake `$<CONFIG>` value; it was not built in this environment, so its CSV field behavior after this change is unverified.

### Correctness checks and timed intervals

The CUDA benchmark does several pre-timing correctness gates: it compares the public AWACS API output against the CPU reference, then separately launches the device-resident sequence and verifies its copied-back output before the timing loop. In the repeated loop:

- `kernel_sequence` timing is bracketed by CUDA events around launches; no correctness comparison is inside this interval.
- `public_api_end_to_end` uses host timestamps around `api_case(...)`; its `equal_batch(...)` correctness comparison occurs after the stop timestamp, so correctness comparison is excluded. The API call still includes selector/dispatch, allocation/free, copies, launches, and synchronous completion as documented in `docs/awacs_experiments.md`.
- `selector_latency` times the selector call alone.

So correctness comparisons are outside the reported timed regions in the current benchmark source. Setup/reference construction and preflight checks are also outside them.

### Same-work comparison

Within a given operation and batch, the device-resident explicit chunk, fixed default, and rule-based arms use the same deterministic coefficient inputs and compare against the same CPU reference. NTT arms compute the same transform; polynomial multiplication arms compute the same full two-forward-transform/base-multiply/inverse sequence. The kernel sequence metric excludes H2D/D2H and per-call allocation, while public API end-to-end includes those costs. These are different timing boundaries and should not be compared as if they measured the same thing.

An important caveat: the repeated `selector_latency` measurement is a separate selector call, not part of the kernel sequence. The fixed/rule policies can map to the same geometry for a given workload; the benchmark is therefore measuring policy/chunk-dispatch overhead and chunking behavior, not distinct kernel algorithms. It does not establish AWACS speedup without actual GPU results. The benchmark source has not run here.

## Python and third-party libraries

The former Python environment diagnostic was replaced with `tools/environment_check.sh`. No Python runtime or third-party Python dependency is required by this project. Linux CPU model parsing now trims whitespace around `/proc/cpuinfo` field names and falls back to DMI/device-tree model files.

The core CPU implementation is C. CUDA code uses CUDA C++ and the CUDA runtime/toolchain; CUDA is an external platform dependency, not a Python library. The normal CPU build has no third-party library linkage declared in `CMakeLists.txt`.

## Remaining work, in priority order

1. Complete and validate ML-KEM keygen, encapsulation, and decapsulation with standardized inputs and official vectors. The current seeded matrix-vector generator is benchmark-only.
2. Validate CUDA kernels and AWACS on supported NVIDIA hardware; this remains unverified on this Mac.
3. OpenACC and MPI+CUDA remain absent and are out of scope.
