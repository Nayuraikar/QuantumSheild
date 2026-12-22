# QuantumShield

QuantumShield is a research prototype for studying GPU execution strategies for NIST ML-KEM (FIPS 203), formerly CRYSTALS-Kyber. Planned parameter sets are ML-KEM-512, ML-KEM-768, and ML-KEM-1024. The project is not a production cryptographic library and makes no FIPS certification or production-security claim.

The CPU foundation now includes modular arithmetic, polynomial addition/subtraction and negacyclic multiplication through the FIPS 203 NTT. CUDA components are optional at configure time and are intended for development on NVIDIA-equipped systems such as Kaggle. No complete ML-KEM pipeline or optimized GPU implementation is claimed yet.

## Local CPU build

Requirements: CMake 3.18 or newer and a C11 compiler (Clang or GCC). CUDA is not required.
Single-configuration builds default to `Release` when `CMAKE_BUILD_TYPE` is not set.

```sh
cmake -S . -B build -DQS_ENABLE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The CPU matrix-vector benchmark can be run with `./build/qs_matvec_benchmark --output matvec.csv`. It generates deterministic benchmark inputs (not cryptographic samples), checks the NTT result against a schoolbook reference before timing, and writes 5 warm-ups, 30 raw observations per method/configuration, median and P95, compiler/build flags, and the configured Git revision. When OpenMP C support is found, the benchmark also compares 1, 2, 4, and 8 threads. Set `OpenMP_ROOT` to a local OpenMP installation when the compiler does not discover it automatically. OpenMP is optional; `-DQS_ENABLE_OPENMP=OFF` builds the serial workload only.

The convenience target `make test` configures CUDA detection automatically and runs the same checks. On a Mac without NVCC, CMake builds CPU modules only.

## CUDA development

CUDA host calls are declared in `include/qs_cuda.h` and remain separate from the CPU reference APIs. Set `QS_CUDA_ARCHITECTURES` to a toolkit-supported architecture when needed; leaving it empty uses the detected toolkit default rather than forcing a GPU target. The initial implementation is correctness-first and has not been GPU-verified in this repository until the CUDA tests pass on an NVIDIA device.

```sh
cmake -S . -B build-cuda -DQS_ENABLE_CUDA=ON -DBUILD_TESTING=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
./build-cuda/qs_cuda_device_info
./build-cuda/qs_cuda_benchmark
```

CTest marks CUDA correctness as skipped when no CUDA device is present. A skipped test is not evidence of CUDA correctness. The benchmark performs a single correctness-checked sample and does not establish a speedup.

## Kaggle GPU setup

In a Kaggle notebook with a GPU accelerator enabled, clone the repository and prepare it:

```sh
git clone <your-repository-url> /kaggle/working/QuantumShield
cd /kaggle/working/QuantumShield
bash tools/kaggle_setup.sh
ctest --test-dir build --output-on-failure
./build/qs_cuda_smoke
```

Alternatively, after making `tools/clone_to_kaggle.sh` available, run it with the repository URL and optional destination. The setup script reports the runtime environment, configures the optional CUDA target, and builds. A successful build alone does not establish CUDA runtime correctness; the smoke test must run on an NVIDIA GPU. `python3 tools/environment_check.py` reports available compiler and GPU details.

## Current scope

- C11 modular arithmetic modulo 3329 and polynomial arithmetic in `Z_3329[X]/(X^256 + 1)`.
- FIPS 203 forward/inverse NTT and quadratic base multiplication, with CPU correctness tests.
- Serial C `t = A·s + e` benchmark workload for `k=2,3,4`, plus an independent schoolbook polynomial-product reference.
- Optional OpenMP execution over independent keys, checked against the serial NTT output.
- Optional CUDA device-information smoke test and a basic modular-add kernel source.
- Architecture, specification, research questions, and measurement methodology in `docs/`.

AWACS (Adaptive Workload-Aware Configuration Selector) is a proposed project component. Its usefulness and contribution must be evaluated against explicit baselines and related work before making novelty or performance claims. See [architecture](docs/architecture.md) and [research gap](docs/research_gap.md).

An initial opt-in AWACS host selector is available in CUDA builds through `qs_awacs_select_configuration` and `qs_cuda_awacs_forward`, `qs_cuda_awacs_inverse`, and `qs_cuda_awacs_poly_mul`. It supports the existing fixed kernel mappings and host-side batch chunking; it does not add alternate kernel geometry or claim a performance improvement. See [AWACS architecture](docs/awacs_architecture.md), [experiments](docs/awacs_experiments.md), and [implementation status](docs/awacs_implementation_status.md).

## Repository map

`include/` contains public interfaces; `src/` contains portable CPU code; `cuda/` contains CUDA experiments; `tests/` contains correctness tests; `benchmarks/` and `experiments/` are reserved for measured evaluation. Benchmark result files should only be populated with actual runs and their environment metadata.

## Specification

FIPS 203 is the authoritative algorithm source: [NIST FIPS 203](https://doi.org/10.6028/NIST.FIPS.203). Implementations must follow the standard exactly. The code here is an incomplete research prototype and must not be used to protect real data.
