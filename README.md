# QuantumShield

QuantumShield is a research prototype for studying GPU execution strategies for NIST ML-KEM (FIPS 203), formerly CRYSTALS-Kyber. Planned parameter sets are ML-KEM-512, ML-KEM-768, and ML-KEM-1024. The project is not a production cryptographic library and makes no FIPS certification or production-security claim.

The CPU foundation now includes modular arithmetic, polynomial addition/subtraction and negacyclic multiplication through the FIPS 203 NTT. CUDA components are optional at configure time and are intended for development on NVIDIA-equipped systems such as Kaggle. The repository includes GPU implementations for the matrix-vector benchmark, but does not claim a complete ML-KEM pipeline or production-ready cryptographic implementation.

## Local CPU build

Requirements: CMake 3.18 or newer and a C11 compiler (Clang or GCC). CUDA is not required.
Single-configuration builds default to `Release` when `CMAKE_BUILD_TYPE` is not set.

```sh
cmake -S . -B build -DQS_ENABLE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The matrix-vector benchmark sweeps 1, 16, 64, 256, 1024, and 4096 independent keys for `k=2,3,4`, with 5 warm-ups and 30 raw observations per method/configuration. CSV output includes timing summaries, CPU model, logical CPU count, compiler/build flags, Git revision, and MPI rank count. The workload also has OpenACC and MPI+CUDA variants. Inputs are deterministic benchmark data, not cryptographic samples. The serial implementation is the exact-output reference for the variants; the unit test also checks the serial path against schoolbook multiplication.

OpenMP and MPI are optional. CMake detects them when `QS_ENABLE_OPENMP` and `QS_ENABLE_MPI` are enabled. For an MPI run, launch the benchmark with the desired rank count, for example `mpirun -n 4 ./build/qs_matvec_benchmark --output results/matvec-mpi-r4.csv`. MPI distributes whole keys, including uneven partitions and ranks assigned zero keys. MPI CSV time metrics report the slowest rank.

When both MPI and CUDA are available, `mpi_cuda_ntt` assigns each local rank to the GPU with the same local rank, supports uneven key partitions, checks output against serial C, and records total, kernel compute, and communication times. The MPI+CUDA correctness tests use one and two ranks and require at least one visible GPU per local rank.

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

## Matrix-vector benchmark results

The repository includes CPU serial/OpenMP, CUDA, MPI, MPI+CUDA, and OpenACC
variants of the matrix-vector benchmark. OpenACC builds separately from
CMake. On a Kaggle GPU notebook, install the GCC 13 NVPTX offload compiler and
run:

```sh
sudo apt-get update
sudo apt-get install -y gcc-13 gcc-13-offload-nvptx
CC=gcc-13 tools/run_openacc.sh
```

To build, test, and benchmark available variants into one folder, run
`tools/run_all.sh`. It stores build products and CSV files in `results/` by
default. OpenACC runs when a GCC NVPTX compiler and visible NVIDIA GPU are
available. The recorded data and results are summarized in [REPORT.md](REPORT.md).
Those CSVs were captured at revision `da00628` on a machine with 4 logical and
2 physical CPU cores. MPI ran on one machine. OpenACC and CUDA use different
kernel designs, so these measurements do not establish that one model is
generally faster. OpenACC CSV metadata has `git_dirty` set to `unknown`.

`tools/generate_report.c` reads the three result CSVs and writes a Markdown
table file and SVG figures. For example:

```sh
cc -std=c11 -O2 tools/generate_report.c -lm -o /tmp/generate-report
mkdir -p tools/report-assets
/tmp/generate-report final_results/matvec-all-ranks1.csv \
  final_results/matvec-all-ranks2.csv final_results/matvec-openacc.csv \
  tools/report-assets
```

## Kaggle GPU setup

In a Kaggle notebook with a GPU accelerator enabled, clone the repository and prepare it:

```sh
git clone <your-repository-url> /kaggle/working/QuantumShield
cd /kaggle/working/QuantumShield
bash tools/kaggle_setup.sh
ctest --test-dir build --output-on-failure
./build/qs_cuda_smoke
```

Alternatively, after making `tools/clone_to_kaggle.sh` available, run it with the repository URL and optional destination. The setup script reports the runtime environment, configures the optional CUDA target, and builds. A successful build alone does not establish CUDA runtime correctness; the smoke test must run on an NVIDIA GPU. `sh tools/environment_check.sh` reports compiler, MPI, CPU, and GPU details.

## Current scope

- C11 modular arithmetic modulo 3329 and polynomial arithmetic in `Z_3329[X]/(X^256 + 1)`.
- FIPS 203 forward/inverse NTT and quadratic base multiplication, with CPU correctness tests.
- Serial C `t = A·s + e` benchmark workload for `k=2,3,4`, plus an independent schoolbook polynomial-product reference.
- Optional OpenMP execution over independent keys, checked against the serial NTT output.
- Optional MPI execution over distributed keys, checked against serial C for 1, 2, and 4 ranks.
- Optional CUDA, MPI+CUDA, and OpenACC matrix-vector benchmark variants; see [REPORT.md](REPORT.md) for recorded performance data.
- Architecture, specification, research questions, and measurement methodology in `docs/`.

AWACS (Adaptive Workload-Aware Configuration Selector) is a proposed project component. Its usefulness and contribution must be evaluated against explicit baselines and related work before making novelty or performance claims. See [architecture](docs/architecture.md) and [research gap](docs/research_gap.md).

An initial opt-in AWACS host selector is available in CUDA builds through `qs_awacs_select_configuration` and `qs_cuda_awacs_forward`, `qs_cuda_awacs_inverse`, and `qs_cuda_awacs_poly_mul`. It supports the existing fixed kernel mappings and host-side batch chunking; it does not add alternate kernel geometry or claim a performance improvement. See [AWACS architecture](docs/awacs_architecture.md), [experiments](docs/awacs_experiments.md), and [implementation status](docs/awacs_implementation_status.md).

## Repository map

`include/` contains public interfaces; `src/` contains portable CPU code; `cuda/` contains CUDA experiments; `tests/` contains correctness tests; `benchmarks/` and `experiments/` are reserved for measured evaluation. Benchmark result files should only be populated with actual runs and their environment metadata.

## Specification

FIPS 203 is the authoritative algorithm source: [NIST FIPS 203](https://doi.org/10.6028/NIST.FIPS.203). Implementations must follow the standard exactly. The code here is an incomplete research prototype and must not be used to protect real data.
# OpenACC matrix-vector benchmark (Kaggle T4 / GCC 13)

OpenACC builds separately from CMake. On a Kaggle GPU notebook, install the
GCC 13 NVPTX offload compiler and run the direct GCC driver script:

```bash
sudo apt-get update
sudo apt-get install -y gcc-13 gcc-13-offload-nvptx
CC=gcc-13 tools/run_openacc.sh
```

To build, test, and benchmark the available CPU, MPI, CUDA, and OpenACC
matrix-vector variants into one folder, run `tools/run_all.sh`. It stores
build products and CSV files in `results/` by default. OpenACC is run when a
GCC NVPTX compiler and visible NVIDIA GPU are available.

The test checks the OpenACC device from inside a compute region and fails when
the region executes on the host. It then compares all output coefficients
against serial C for k=2, 3, and 4 at 1, 16, 17, 256, and 1024 keys. The
benchmark uses 1, 16, 64, 256, 1024, and 4096 keys for every method, with five
warm-ups and 30 measured repetitions. It writes `compute`,
`transfer` (host to device plus device to host), and `end_to_end` rows to the
same CSV schema as the other methods, including compiler flags, build type,
and Git revision metadata. OpenACC timings are not available on
machines without a working NVPTX device compiler and GPU.
