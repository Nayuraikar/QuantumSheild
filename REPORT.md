# Matrix-vector benchmark results

## Scope and method

The benchmark computes `t = A·s + e` for `k=2,3,4` and key counts 1, 16,
64, 256, 1024, and 4096. The CSVs contain five warm-ups and 30 measured runs;
the tables report the recorded median in milliseconds. These are deterministic
benchmark inputs, not cryptographic samples, and this workload is not a full
ML-KEM implementation.

The serial, OpenMP, CUDA, and one-rank MPI/MPI+CUDA rows come from
`final_results/matvec-all-ranks1.csv`. The two-rank MPI and MPI+CUDA rows come
only from `final_results/matvec-all-ranks2.csv`. OpenACC rows come from
`final_results/matvec-openacc.csv`. OpenMP selects the lowest recorded median
thread count separately for each `k` and key count. MPI entries use the CSV's
`total` metric; other entries use `end_to_end`. The speedup table divides the
serial median by each method's median at 4096 keys.

The data was recorded at revision `da00628`. The CSV metadata reports an Intel
Xeon CPU at 2.00 GHz, 4 logical cores, GCC 13.3 for the general run, and GCC 13
for OpenACC. OpenACC's `git_dirty` metadata is `unknown`.

## Median time by key count

Times are milliseconds. The OpenMP value in parentheses is its selected thread
count.

| k | Keys | Serial | OpenMP best (threads) | CUDA | MPI 1 rank | MPI+CUDA 1 rank | MPI 2 ranks | MPI+CUDA 2 ranks | OpenACC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 0.341 | 0.339 (1) | 0.194 | 0.314 | 0.195 | 0.343 | 0.213 | 6.799 |
| 2 | 16 | 5.008 | 2.042 (4) | 0.297 | 4.991 | 0.324 | 2.768 | 0.301 | 4.124 |
| 2 | 64 | 20.160 | 8.668 (4) | 0.706 | 20.070 | 0.781 | 11.290 | 0.567 | 4.374 |
| 2 | 256 | 80.563 | 33.322 (4) | 2.242 | 82.834 | 4.019 | 45.728 | 1.689 | 7.089 |
| 2 | 1024 | 324.377 | 135.641 (4) | 7.199 | 335.625 | 19.469 | 178.126 | 6.816 | 12.035 |
| 2 | 4096 | 1302.284 | 541.563 (8) | 23.676 | 1343.384 | 78.452 | 684.101 | 34.802 | 40.830 |
| 3 | 1 | 0.693 | 0.697 (2) | 0.247 | 0.692 | 0.248 | 0.793 | 0.252 | 3.816 |
| 3 | 16 | 11.287 | 4.613 (4) | 0.459 | 11.343 | 0.477 | 6.348 | 0.357 | 4.135 |
| 3 | 64 | 45.519 | 18.744 (4) | 1.328 | 45.728 | 1.403 | 24.652 | 0.901 | 9.758 |
| 3 | 256 | 185.477 | 75.435 (4) | 4.602 | 182.931 | 4.902 | 92.117 | 2.827 | 10.149 |
| 3 | 1024 | 733.130 | 303.835 (4) | 13.187 | 733.167 | 19.222 | 380.677 | 12.261 | 12.479 |
| 3 | 4096 | 2937.071 | 1223.051 (4) | 49.254 | 2980.862 | 120.325 | 1578.252 | 55.475 | 42.808 |
| 4 | 1 | 1.234 | 1.225 (1) | 0.254 | 1.233 | 0.255 | 1.402 | 0.260 | 3.817 |
| 4 | 16 | 20.426 | 8.401 (4) | 0.683 | 20.062 | 0.710 | 10.983 | 0.504 | 4.157 |
| 4 | 64 | 81.622 | 33.844 (4) | 2.149 | 80.972 | 2.202 | 43.652 | 1.299 | 5.019 |
| 4 | 256 | 329.209 | 136.649 (4) | 7.908 | 326.003 | 7.025 | 173.989 | 4.547 | 11.532 |
| 4 | 1024 | 1316.493 | 542.202 (4) | 20.054 | 1309.347 | 29.545 | 657.571 | 20.332 | 12.838 |
| 4 | 4096 | 5225.543 | 2164.811 (8) | 80.848 | 5261.043 | 152.066 | 2679.914 | 84.570 | 44.477 |

![Log-log median time by key count for k=2](tools/report-assets/time-k2.svg)

![Log-log median time by key count for k=3](tools/report-assets/time-k3.svg)

![Log-log median time by key count for k=4](tools/report-assets/time-k4.svg)

## Speedup at 4096 keys

Speedup is relative to serial for the same `k` and CSV workload. Values below
1 mean the measured time exceeded the serial time.

| k | OpenMP best | CUDA | MPI 1 rank | MPI+CUDA 1 rank | MPI 2 ranks | MPI+CUDA 2 ranks | OpenACC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.40x | 55.00x | 0.97x | 16.60x | 1.90x | 37.42x | 31.90x |
| 3 | 2.40x | 59.63x | 0.99x | 24.41x | 1.86x | 52.94x | 68.61x |
| 4 | 2.41x | 64.63x | 0.99x | 34.36x | 1.95x | 61.79x | 117.49x |

![Speedup at 4096 keys](tools/report-assets/speedup-4096.svg)

## Findings and limitations

In these measurements, median time increases with key count for every method
and each `k`. At 4096 keys, the two-rank MPI totals are about half the
corresponding serial times, while one-rank MPI totals are close to serial.
CUDA and OpenACC times are lower than the serial times in these CSVs, and the
reported OpenMP best uses four threads for most configurations but eight for
the largest k=2 and k=4 cases.

These results come from a machine with 4 logical and 2 physical CPU cores.
MPI was run on one machine, so the two-rank measurements do not show
multi-machine scaling. OpenACC and CUDA use different kernel designs; the
measurements do not support a general claim that one model is faster. Results
describe this dataset, implementation, machine, toolchain, and workload only.

The implementations distribute independent keys. CUDA batches NTT operations
and polynomial products; OpenACC parallelizes key/row/column work and gives
each output coefficient one writer for accumulation. MPI distributes whole
keys, and MPI+CUDA assigns a local GPU to each rank. The input generator is
deterministic benchmark data and does not provide cryptographic sampling.
