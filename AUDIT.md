# QuantumShield repository audit

Audit date: 2026-12-23

## Current implementation

QuantumShield is a research prototype, not a complete ML-KEM implementation
or production cryptographic library. It contains C11 modular arithmetic,
polynomial operations, and a CPU NTT; optional CUDA code; and a matrix-vector
workload `t = A·s + e` for `k=2,3,4`.

| Area | Current state | Evidence and scope |
| --- | --- | --- |
| CPU arithmetic and NTT | Implemented | `src/math/` and `src/ntt/`; CPU tests cover arithmetic, NTT, and matrix-vector behavior. |
| Serial/OpenMP matvec | Implemented | `src/math/qs_matvec.c`; OpenMP distributes independent keys and is checked against serial output. |
| MPI matvec | Implemented | `src/math/qs_matvec_mpi.c`; distributes whole keys and records total, compute, and communication timing. |
| CUDA matvec | Implemented for the benchmark | `cuda/runtime/matvec.cu` and CUDA NTT/kernel sources; reported data comes from the supplied Kaggle CSV. |
| MPI+CUDA matvec | Implemented for the benchmark | `src/math/qs_matvec_mpi_cuda.c`; each local rank uses its same-index GPU and MPI gathers results. |
| OpenACC matvec | Implemented for the benchmark | `src/math/qs_matvec_openacc.c`; GCC NVPTX offload build/run script is `tools/run_openacc.sh`. |
| AWACS | Partial prototype | Host-side selector and chunking interfaces exist; they do not establish a performance improvement. |
| Complete ML-KEM | Not implemented | No complete key generation, encapsulation, or decapsulation flow is claimed. |

The benchmark inputs are deterministic and are not cryptographic samples. The
matrix-vector measurements do not establish security or complete ML-KEM
performance.

## Benchmark results audit

`REPORT.md` summarizes the three supplied CSV datasets, each recorded at
revision `da00628`. `tools/generate_report.c` reads those CSVs and creates a
Markdown table plus three log-log time plots and a speedup plot under
`tools/report-assets/`.

| Input data | Methods used |
| --- | --- |
| `final_results/matvec-all-ranks1.csv` | Serial, OpenMP, CUDA, MPI 1 rank, MPI+CUDA 1 rank |
| `final_results/matvec-all-ranks2.csv` | MPI 2 ranks, MPI+CUDA 2 ranks only |
| `final_results/matvec-openacc.csv` | OpenACC only |

Each table time is the recorded median in milliseconds. Serial/OpenMP/CUDA and
OpenACC use `end_to_end`; MPI and MPI+CUDA use the CSV `total` metric. The
OpenMP row takes the lowest recorded median independently for each `k` and key
count. Speedups at 4096 keys are calculated as serial median divided by the
method median for the matching `k`.

The k=4, 4096-key medians agree with the expected checkpoint: serial
5225.543 ms, CUDA 80.848 ms, and OpenACC 44.477 ms. The CSV metadata reports
4 logical CPU cores; the benchmark machine has 2 physical cores. MPI ran on
one machine. OpenACC and CUDA use different kernel designs, so their values do
not justify a general comparison of which model is faster. The OpenACC CSV's
`git_dirty` field is `unknown`.

The benchmark shows increasing median time with increasing key count for each
method and `k`. At 4096 keys, two-rank MPI has about half the serial time;
one-rank MPI is close to serial. CUDA and OpenACC are below serial in these
measurements. These findings apply only to this run, machine, toolchain, and
workload.

## Build and verification notes

CPU and CUDA build/test instructions are in `README.md`. OpenACC is built
separately with GCC NVPTX through `tools/run_openacc.sh`. `tools/run_all.sh`
coordinates available variants and writes run artifacts under `results/` by
default. A build success alone does not prove GPU execution; CUDA/OpenACC
device behavior requires an NVIDIA device and a working offload runtime.

The report generator was compiled with a C11 compiler and run against the
three result CSVs. It does not alter any CSV. No changes were made to
`final_results/`.
