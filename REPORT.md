# Matrix-vector implementation report

## Scope and design

The workload computes `t = A·s + e` for `k=2,3,4` using the repository's
modular arithmetic and FIPS 203 polynomial NTT. The serial C implementation is
the output reference. Inputs are deterministic benchmark data, not
cryptographic samples; this repository is not a complete ML-KEM implementation.

## Implementations and parallel work

| Version | Work distribution | Main implementation |
| --- | --- | --- |
| Serial C | Processes keys and each matrix row/column product serially. | `src/math/qs_matvec.c`, `src/ntt/qs_ntt.c` |
| OpenMP | Assigns independent keys to CPU threads; each key's rows and columns remain local to that worker. | `src/math/qs_matvec.c` |
| CUDA | Packs matrix, secret, and error polynomials, then runs batched forward NTT, base multiplication, inverse NTT, and row accumulation on the GPU. Reuses host and device work buffers. | `cuda/runtime/matvec.cu`, `cuda/ntt/`, `cuda/kernels/` |
| MPI | Distributes whole keys with `Scatterv`, computes each rank's keys with serial C, and gathers results with `Gatherv`. Quotient/remainder partitioning supports uneven counts. | `src/math/qs_matvec_mpi.c` |
| OpenACC | Runs independent key/row/column polynomial products, then gives each output coefficient one writer that accumulates the column partials. | `src/math/qs_matvec_openacc.c` |
| MPI+CUDA | Distributes whole keys across ranks; local rank selects the same-index GPU. Each rank runs CUDA matvec, then rank 0 gathers the results. | `src/math/qs_matvec_mpi_cuda.c` |

## Measurement method

The matvec benchmark uses the same seeded inputs for serial, OpenMP, CUDA,
MPI, and MPI+CUDA. It checks outputs against serial C outside timed intervals.
The configured key counts are 1, 16, 64, 256, 1024, and 4096; `k` is 2, 3,
and 4. Repeated benchmark cases use five warm-ups and 30 measured runs.

CUDA `compute` is the CUDA-event interval around the device kernel sequence.
MPI+CUDA `compute` uses that same `device_compute_ms` field. MPI+CUDA
`communication` times key scatter and result gather. Its additional `cuda_runtime`
metric is the CUDA matvec call's end-to-end time minus device compute; this
covers host packing/allocation, device allocation, H2D/D2H and unpacking.
`mpi_control` is the remaining rank-local total after subtracting those CUDA
and data-transfer intervals; it includes MPI status coordination. The reported
MPI values are maxima across ranks. Consequently, independently reduced
component maxima may not sum exactly to the total for multi-rank runs.

For the values supplied in the task, `153 - 73 - 37 = 43 ms` remains after
subtracting kernel compute and scatter/gather time. The 73 ms `compute` has the
same event-based definition as CUDA's `compute` row. The new `cuda_runtime` and
`mpi_control` rows separate the two sources of remaining time on the next CSV
run. The supplied summary is not a CSV, so no values are entered in the result
tables below.

## Correctness results

Fill this table only from supplied CSVs or test output.

| Version | k=2 | k=3 | k=4 | Ranks | Correctness evidence |
| --- | --- | --- | --- | ---: | --- |

## Performance results

Fill this table only from supplied CSVs. Times are milliseconds; leave absent
metrics blank.

| Version | k | Keys | Ranks | Total | Compute | Communication | CUDA runtime | MPI control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

## Limitations

- The generator does not provide cryptographic sampling or secret material.
- Results apply only to this matrix-vector microbenchmark, not full ML-KEM.
- CUDA and OpenACC correctness and performance depend on the installed GPU,
  driver, compiler, and offload runtime. OpenACC uses GCC NVPTX flags configured
  for the Kaggle T4 setup.
- MPI+CUDA requires one visible GPU for each local rank. A two-rank run on one
  T4 is skipped or unavailable; test the two-rank case on a host with two GPUs.
- This Mac has no CUDA compiler or GPU. The corrected OpenACC script has been
  dry-run with a compiler-argument capture stub, but that does not test NVPTX
  compilation or device execution.

## Kaggle commands

```bash
sudo apt-get update
sudo apt-get install -y gcc-13 gcc-13-offload-nvptx
CC=gcc-13 tools/run_openacc.sh
tools/run_all.sh
```

`run_all.sh` prints each stage and writes successful CSVs under `results/`.
Each benchmark writes to a temporary CSV and replaces its final CSV only after
success, so a later stage failure leaves earlier successful CSVs intact.
