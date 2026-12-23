# QuantumShield Runbook

## 1. What the Project Does, Real Use, and Limitations

QuantumShield benchmarks and studies the core polynomial-ring matrix-vector multiplication `t = A·s + e` in $\mathbb{Z}_{3329}[X]/(X^{256}+1)$ using the FIPS 203 (ML-KEM) Number Theoretic Transform (NTT) for security parameters `k = 2, 3, 4` (corresponding to ML-KEM-512, ML-KEM-768, and ML-KEM-1024) and key batch sizes `1, 16, 64, 256, 1024, 4096`.

- **Real use**: Evaluating parallelization strategies (OpenMP, MPI, CUDA, MPI+CUDA, OpenACC) and GPU optimisation factors (thread mapping, modular reduction, and on-GPU FIPS 203 `SampleNTT` matrix generation) for high-throughput post-quantum key generation / encapsulation workloads.
- **Limitations**:
  - Not a full ML-KEM implementation (implements FIPS 203 public key `ek` generation only; no key encapsulation/decapsulation or ciphertext compression).
  - Baseline `qs_matvec_generate` (`matvec_std`) and Stage 1–3 benchmarks use deterministic xorshift64 inputs, not cryptographic randomness or CBD sampling.
  - `src/mlkem/qs_mlkem_ek.c` implements FIPS 203 `SHA3-512(d||k)`, `SHAKE256` + `SamplePolyCBD` for `s, e`, `SampleNTT` for `A`, and `ByteEncode12` for `ek` (benchmarked in `qs_mlkem_ek_benchmark` with synthetic seeded `d` values).
  - All MPI measurements were run on a single 4-logical-core machine, so they do not demonstrate multi-node network scaling.

---

## 2. Folder Structure

- `include/` — Public C headers (`qs_params.h`, `qs_types.h`, `qs_math.h`, `qs_poly.h`, `qs_ntt.h`, `qs_matvec.h`, `qs_cuda.h`, `qs_stage1.h`, `qs_stage2.h`, `qs_stage3.h`).
- `src/` — CPU C11 implementations:
  - `src/math/` — `qs_math.c`, `qs_poly.c`, `qs_matvec.c` (Serial & OpenMP), `qs_matvec_mpi.c`, `qs_matvec_mpi_cuda.c`, `qs_matvec_openacc.c`.
  - `src/ntt/` — `qs_ntt.c` (FIPS 203 forward/inverse NTT and base multiplication).
  - `src/symmetric/` — `qs_shake128.c` (Keccak-f[1600] / SHAKE128, rate 168 bytes).
  - `src/sampling/` — `qs_sample_ntt.c` (FIPS 203 `SampleNTT` and `qs_matvec_ntt_domain_cpu`).
- `cuda/` — CUDA `.cu` / `.cuh` kernels and runtime:
  - `cuda/math/`, `cuda/ntt/`, `cuda/kernels/`, `cuda/runtime/` — Baseline CUDA implementation (`matvec.cu`, `ntt_basic.cu`, `intt.cu`, `base_mul.cu`, etc.).
  - `cuda/stage1/` — NTT mapping study (`ntt_mappings_detail.cuh`, `ntt_mappings.cu`).
  - `cuda/stage2/` — Modular reduction study (`reductions.cuh`, `reduction_study.cu`).
  - `cuda/stage3/` — GPU `SampleNTT` & NTT-domain matvec (`sample_ntt.cuh`, `sample_ntt.cu`).
  - `cuda/stage4/` — GPU device info helper (`study_gpu_info.cu`).
- `tests/` — CPU, MPI, OpenACC, and CUDA correctness tests (`test_math.c`, `test_poly_ntt.c`, `test_matvec.c`, `test_matvec_mpi.c`, `test_matvec_mpi_cuda.c`, `test_matvec_openacc.c`, `test_cuda.cu`, `test_stage1_host.cpp`, `test_stage1_cuda.cu`, `test_stage2_host.cpp`, `test_stage2_cuda.cu`, `test_stage3_host.cpp`, `test_stage3_cuda.cu`).
- `benchmarks/` — `matvec_benchmark.c` (baseline), `cuda_benchmark.cu` (AWACS), `study_benchmark.c` (Stage 1–4 study).
- `tools/` — Build/run scripts (`run_all.sh`, `run_openacc.sh`, `run_study.sh`, `kaggle_setup.sh`, `clone_to_kaggle.sh`, `environment_check.sh`) and C report generators (`generate_report.c`, `generate_study_report.c`, `generate_runbook_tables.c`).
- `final_results/` — Recorded baseline CSVs (`matvec-all-ranks1.csv`, `matvec-all-ranks2.csv`, `matvec-openacc.csv`) and `run_all.log`.
- `new_results/` — Recorded optimisation study CSVs (`study-stage1.csv`, `study-stage3.csv`).
- `ui/` — Plain-JS/Canvas web interface (`index.html`, `styles.css`, `shared.js`, `page_*.js`, `main.js`, `data.js`, `study_data.js`, `gen_data.c`, `gen_study_data.c`, `start.sh`).

---

## 3. Build, Test, and Run

### A. On macOS (CPU-only; no CUDA GPU)

> **Requires GPU**: CUDA, MPI+CUDA, OpenACC, `test_cuda`, `test_stage1_cuda`, `test_stage2_cuda`, `test_stage3_cuda`, `qs_cuda_benchmark`, and `qs_study_benchmark` all require an NVIDIA GPU + `nvcc` (or `gcc-13` with NVPTX offload for OpenACC).

```bash
git clone <YOUR_REPO_URL> QuantumShield
cd QuantumShield
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build -E mpi --output-on-failure
```

- Run CPU-only baseline benchmark (Serial, and OpenMP if `libomp` is installed):
  ```bash
  ./build/qs_matvec_benchmark --output results/mac-cpu.csv
  ```
- Individual CMake stage toggles (default `ON`): `-DQS_ENABLE_STAGE1=ON|OFF`, `-DQS_ENABLE_STAGE2=ON|OFF`, `-DQS_ENABLE_STAGE3=ON|OFF`, `-DQS_ENABLE_STAGE4=ON|OFF`.

### B. On Kaggle (NVIDIA GPU + CUDA + MPI)

```bash
git clone <YOUR_REPO_URL> /kaggle/working/QuantumShield
cd /kaggle/working/QuantumShield
bash tools/kaggle_setup.sh
```

1. **Build and run all tests (including CUDA & MPI)**:
   ```bash
   cmake -S . -B build-study -DCMAKE_BUILD_TYPE=Release \
     -DQS_ENABLE_CUDA=ON -DQS_ENABLE_MPI=ON -DBUILD_TESTING=ON
   cmake --build build-study --parallel
   ctest --test-dir build-study --output-on-failure
   ```
2. **Run baseline benchmark suite (`tools/run_all.sh`)**:
   ```bash
   QS_RESULTS_DIR=results bash tools/run_all.sh
   ```
   (Runs CTest, `qs_matvec_benchmark` for 1 rank, `mpirun -n 2 qs_matvec_benchmark` for 2 ranks, and `tools/run_openacc.sh` if `gcc-13` NVPTX is present.)
3. **Run optimisation study (`tools/run_study.sh`)**:
   ```bash
   bash tools/run_study.sh
   ```
   Or run `qs_study_benchmark` directly with filters:
   ```bash
   ./build-study/qs_study_benchmark --quick --output new_results/study-quick.csv
   ./build-study/qs_study_benchmark --stage 1 --output new_results/study-stage1.csv
   ./build-study/qs_study_benchmark --stage 3 --output new_results/study-stage3.csv
   # Flags: --stage {all|1|3} --mapping {all|baseline|per_key|per_poly|per_butterfly}
   #        --reduction {all|mod_q|barrett|montgomery} --k {all|2|3|4}
   #        --keys {all|1|16|64|256|1024|4096} --quick --output PATH
   ```

---

## 4. Regenerating Reports, UI Data, and Opening the UI

All report and UI numbers are generated from the CSVs by C programs:

```bash
# 1. Regenerate baseline report assets (tools/report-assets/results.md + SVGs)
cc -O2 -Wall -Wextra tools/generate_report.c -lm -o /tmp/gen_report
/tmp/gen_report final_results/matvec-all-ranks1.csv final_results/matvec-all-ranks2.csv final_results/matvec-openacc.csv tools/report-assets

# 2. Regenerate study report markdown (tools/report-assets/study-results.md)
cc -O2 -Wall -Wextra tools/generate_study_report.c -o /tmp/gen_study_report
/tmp/gen_study_report new_results/study-stage1.csv new_results/study-stage3.csv tools/report-assets/study-results.md

# 3. Regenerate UI data files (ui/data.js and ui/study_data.js)
cc -O2 -Wall -Wextra ui/gen_data.c -o /tmp/gen_data
/tmp/gen_data final_results/matvec-all-ranks1.csv final_results/matvec-all-ranks2.csv final_results/matvec-openacc.csv ui/data.js
cc -O2 -Wall -Wextra ui/gen_study_data.c -o /tmp/gen_study_data
/tmp/gen_study_data new_results/study-stage1.csv new_results/study-stage3.csv ui/study_data.js

# 4. Regenerate RUNBOOK result tables
cc -O2 -Wall -Wextra tools/generate_runbook_tables.c -o /tmp/gen_runbook_tables
/tmp/gen_runbook_tables > /tmp/runbook_tables.md

# 5. Open UI in browser (or double-click ui/index.html)
bash ui/start.sh
```

---

## 5. Common Errors Hit & Fixes

1. **`matvec_std` `per_key` (`keys >= 16`) and following `per_poly` failed with `mismatch` on Kaggle**:
   - *Cause*: In `cuda/stage1/ntt_mappings.cu`, `g_ws.d_results` checked `g_ws.key_cap` after `ensure_buf` had already grown `g_ws.key_cap` for `d_keys`, so `d_results` remained sized for 1 key and caused out-of-bounds writes (`cudaErrorIllegalAddress`).
   - *Fix*: Gave every device pointer in `Stage1Workspace` and `Stage3Workspace` its own `*_cap` field, added `check_cuda`/`check_s3_cuda` error logging, and separated `cuda_error` from `mismatch` in `benchmarks/study_benchmark.c`.
2. **Mac sandbox `matrix_vector_mpi_*_ranks` segfault in `PMIx_Finalize`**:
   - *Cause*: OpenMPI PMIx teardown uses local sockets/shared memory restricted by the macOS sandbox.
   - *Fix*: Run non-MPI tests on Mac with `ctest --test-dir build -E mpi --output-on-failure`.
3. **OpenMP warning on AppleClang**:
   - *Cause*: macOS AppleClang does not ship `libomp` by default.
   - *Fix*: CMake disables OpenMP automatically on Mac; full OpenMP benchmarks run on Linux/Kaggle with GCC.
4. **No CUDA compiler on Mac**:
   - *Cause*: Apple Silicon Macs have no NVIDIA GPU or `nvcc`.
   - *Fix*: CMake builds CPU targets on Mac; `__host__ __device__` logic is tested via `test_stage1_host`, `test_stage2_host`, and `test_stage3_host`, while `.cu` kernels are built and tested on Kaggle.

---

## 6. Complete Recorded Results

> **Non-comparability notice**:
> - `final_results/` (`qs_matvec_benchmark`) and `new_results/` (`qs_study_benchmark`) are **not comparable**: `study-stage1.csv` (`matvec_std`) includes CPU `qs_matvec_generate` inside `end_to_end`, whereas `final_results/` excludes input generation from `end_to_end`.
> - Within `new_results/`, `matvec_std` (`study-stage1.csv`) and `ntt_domain_gen` (`study-stage3.csv`) are **not comparable** either: `matvec_std` generates `A` on CPU and runs forward NTT on `A`, `s` and inverse NTT on products; `ntt_domain_gen` generates `A` directly in the NTT domain on GPU via FIPS 203 `SampleNTT` and keeps `t` in the NTT domain.

### CSV Row-Count Verification

| File | Data Rows | `status=ok` Rows | Dropped / Non-ok Rows |
|---|---:|---:|---:|
| `final_results/matvec-all-ranks1.csv` | 12420 | 12420 | 0 |
| `final_results/matvec-all-ranks2.csv` | 12420 | 12420 | 0 |
| `final_results/matvec-openacc.csv` | 2160 | 2160 | 0 |
| `new_results/study-stage1.csv` | 720 | 720 | 0 |
| `new_results/study-stage3.csv` | 648 | 648 | 0 |
| **Total** | **28368** | **28368** | **0** |

### Result Set 1: `final_results/` (Baseline Implementations, ms)

All times in milliseconds (`median / p95`). OpenMP selects the lowest median thread count per `(k, keys)`.

| k | Keys | Serial (med / p95) | OpenMP best (med / p95, th) | CUDA (med / p95) | MPI 1r (med / p95) | MPI+CUDA 1r (med / p95) | MPI 2r (med / p95) | MPI+CUDA 2r (med / p95) | OpenACC (med / p95) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 0.341 / 0.436 | 0.339 / 0.352 (1) | 0.194 / 0.199 | 0.314 / 0.382 | 0.195 / 0.200 | 0.343 / 0.371 | 0.213 / 0.232 | 6.799 / 6.890 |
| 2 | 16 | 5.008 / 5.526 | 2.042 / 2.395 (4) | 0.297 / 0.337 | 4.991 / 5.250 | 0.324 / 0.335 | 2.768 / 3.243 | 0.301 / 0.354 | 4.124 / 4.196 |
| 2 | 64 | 20.160 / 21.504 | 8.668 / 15.662 (4) | 0.706 / 0.716 | 20.070 / 20.817 | 0.781 / 0.819 | 11.290 / 12.334 | 0.567 / 0.583 | 4.374 / 4.448 |
| 2 | 256 | 80.563 / 82.737 | 33.322 / 36.965 (4) | 2.242 / 2.269 | 82.834 / 86.064 | 4.019 / 4.207 | 45.728 / 53.359 | 1.689 / 1.775 | 7.089 / 12.796 |
| 2 | 1024 | 324.377 / 333.804 | 135.641 / 137.628 (4) | 7.199 / 8.509 | 335.625 / 359.276 | 19.469 / 20.826 | 178.126 / 186.637 | 6.816 / 7.328 | 12.035 / 17.047 |
| 2 | 4096 | 1302.284 / 1331.706 | 541.563 / 574.130 (8) | 23.676 / 28.609 | 1343.384 / 1385.567 | 78.452 / 79.940 | 684.101 / 751.349 | 34.802 / 35.878 | 40.830 / 43.970 |
| 3 | 1 | 0.693 / 0.751 | 0.697 / 0.742 (2) | 0.247 / 0.261 | 0.692 / 0.787 | 0.248 / 0.250 | 0.793 / 0.927 | 0.252 / 0.259 | 3.816 / 3.885 |
| 3 | 16 | 11.287 / 11.921 | 4.613 / 4.903 (4) | 0.459 / 0.465 | 11.343 / 12.180 | 0.477 / 0.510 | 6.348 / 6.888 | 0.357 / 0.370 | 4.135 / 4.252 |
| 3 | 64 | 45.519 / 52.059 | 18.744 / 21.527 (4) | 1.328 / 1.356 | 45.728 / 52.984 | 1.403 / 1.451 | 24.652 / 25.906 | 0.901 / 0.959 | 9.758 / 9.807 |
| 3 | 256 | 185.477 / 203.315 | 75.435 / 79.758 (4) | 4.602 / 4.644 | 182.931 / 188.383 | 4.902 / 5.002 | 92.117 / 101.289 | 2.827 / 2.910 | 10.149 / 12.880 |
| 3 | 1024 | 733.130 / 762.286 | 303.835 / 326.425 (4) | 13.187 / 18.746 | 733.167 / 756.119 | 19.222 / 21.562 | 380.677 / 423.091 | 12.261 / 12.713 | 12.479 / 17.017 |
| 3 | 4096 | 2937.071 / 2983.223 | 1223.051 / 1271.515 (4) | 49.254 / 51.894 | 2980.862 / 3034.814 | 120.325 / 121.445 | 1578.252 / 1653.755 | 55.475 / 56.386 | 42.808 / 45.136 |
| 4 | 1 | 1.234 / 1.397 | 1.225 / 1.253 (1) | 0.254 / 0.263 | 1.233 / 1.426 | 0.255 / 0.295 | 1.402 / 1.633 | 0.260 / 0.280 | 3.817 / 3.859 |
| 4 | 16 | 20.426 / 21.826 | 8.401 / 9.124 (4) | 0.683 / 0.694 | 20.062 / 21.798 | 0.710 / 0.738 | 10.983 / 11.360 | 0.504 / 0.545 | 4.157 / 4.208 |
| 4 | 64 | 81.622 / 84.095 | 33.844 / 36.075 (4) | 2.149 / 2.205 | 80.972 / 87.191 | 2.202 / 2.275 | 43.652 / 45.885 | 1.299 / 1.350 | 5.019 / 10.715 |
| 4 | 256 | 329.209 / 353.422 | 136.649 / 141.413 (4) | 7.908 / 8.122 | 326.003 / 335.577 | 7.025 / 8.365 | 173.989 / 183.319 | 4.547 / 4.675 | 11.532 / 12.874 |
| 4 | 1024 | 1316.493 / 1361.045 | 542.202 / 596.668 (4) | 20.054 / 33.686 | 1309.347 / 1366.452 | 29.545 / 32.348 | 657.571 / 711.482 | 20.332 / 21.015 | 12.838 / 21.790 |
| 4 | 4096 | 5225.543 / 5305.210 | 2164.811 / 2290.108 (8) | 80.848 / 81.784 | 5261.043 / 5525.710 | 152.066 / 159.606 | 2679.914 / 2935.353 | 84.570 / 89.191 | 44.477 / 47.045 |

### Result Set 2A: `new_results/study-stage1.csv` (`matvec_std`, ms)

All values are `median / p95` in milliseconds.

| k | Keys | Mapping | Reduction | Generation (CPU) | Transfer | Compute (GPU) | End-to-End |
|---:|---:|---|---|---:|---:|---:|---:|
| 2 | 1 | baseline | mod_q | 0.006 / 0.006 | 0.012 / 0.015 | 0.092 / 0.107 | 0.119 / 0.133 |
| 2 | 1 | per_key | mod_q | 0.006 / 0.007 | 0.020 / 0.037 | 11.287 / 22.983 | 11.323 / 23.037 |
| 2 | 1 | per_key | barrett | 0.006 / 0.007 | 0.018 / 0.025 | 7.372 / 7.377 | 7.405 / 7.417 |
| 2 | 1 | per_key | montgomery | 0.006 / 0.007 | 0.020 / 0.039 | 7.137 / 7.142 | 7.173 / 7.206 |
| 2 | 1 | per_poly | mod_q | 0.006 / 0.009 | 0.016 / 0.038 | 3.865 / 3.880 | 3.901 / 3.947 |
| 2 | 1 | per_poly | barrett | 0.006 / 0.008 | 0.015 / 0.030 | 2.803 / 2.812 | 2.834 / 2.866 |
| 2 | 1 | per_poly | montgomery | 0.006 / 0.007 | 0.014 / 0.028 | 2.635 / 2.640 | 2.663 / 2.691 |
| 2 | 1 | per_butterfly_smem | mod_q | 0.006 / 0.007 | 0.012 / 0.013 | 0.049 / 0.051 | 0.076 / 0.077 |
| 2 | 1 | per_butterfly_smem | barrett | 0.006 / 0.006 | 0.013 / 0.013 | 0.040 / 0.041 | 0.066 / 0.070 |
| 2 | 1 | per_butterfly_smem | montgomery | 0.006 / 0.006 | 0.012 / 0.017 | 0.037 / 0.038 | 0.064 / 0.068 |
| 2 | 16 | baseline | mod_q | 0.099 / 0.133 | 0.030 / 0.057 | 0.106 / 0.133 | 0.264 / 0.334 |
| 2 | 16 | per_key | mod_q | 0.103 / 0.163 | 0.069 / 0.109 | 11.376 / 11.379 | 11.581 / 11.666 |
| 2 | 16 | per_key | barrett | 0.099 / 0.140 | 0.065 / 0.082 | 7.860 / 7.866 | 8.055 / 8.109 |
| 2 | 16 | per_key | montgomery | 0.102 / 0.123 | 0.066 / 0.078 | 7.250 / 7.253 | 7.451 / 7.482 |
| 2 | 16 | per_poly | mod_q | 0.100 / 0.137 | 0.035 / 0.053 | 4.065 / 4.072 | 4.229 / 4.288 |
| 2 | 16 | per_poly | barrett | 0.099 / 0.110 | 0.033 / 0.044 | 3.046 / 3.048 | 3.206 / 3.225 |
| 2 | 16 | per_poly | montgomery | 0.099 / 0.114 | 0.036 / 0.062 | 2.848 / 2.854 | 3.009 / 3.063 |
| 2 | 16 | per_butterfly_smem | mod_q | 0.093 / 0.111 | 0.030 / 0.032 | 0.054 / 0.056 | 0.200 / 0.226 |
| 2 | 16 | per_butterfly_smem | barrett | 0.099 / 0.114 | 0.030 / 0.048 | 0.043 / 0.044 | 0.196 / 0.221 |
| 2 | 16 | per_butterfly_smem | montgomery | 0.099 / 0.107 | 0.030 / 0.035 | 0.040 / 0.041 | 0.193 / 0.203 |
| 2 | 64 | baseline | mod_q | 0.410 / 0.446 | 0.090 / 0.103 | 0.214 / 0.217 | 0.789 / 0.836 |
| 2 | 64 | per_key | mod_q | 0.409 / 0.472 | 0.209 / 0.231 | 11.544 / 11.550 | 12.239 / 12.361 |
| 2 | 64 | per_key | barrett | 0.401 / 0.440 | 0.195 / 0.214 | 7.999 / 8.003 | 8.678 / 8.720 |
| 2 | 64 | per_key | montgomery | 0.410 / 0.455 | 0.197 / 0.224 | 7.415 / 7.420 | 8.105 / 8.159 |
| 2 | 64 | per_poly | mod_q | 0.407 / 0.442 | 0.095 / 0.125 | 4.333 / 4.342 | 4.916 / 4.974 |
| 2 | 64 | per_poly | barrett | 0.405 / 0.460 | 0.093 / 0.108 | 3.333 / 3.344 | 3.911 / 3.969 |
| 2 | 64 | per_poly | montgomery | 0.404 / 0.447 | 0.093 / 0.108 | 3.138 / 3.150 | 3.719 / 3.769 |
| 2 | 64 | per_butterfly_smem | mod_q | 0.395 / 0.431 | 0.089 / 0.104 | 0.103 / 0.109 | 0.670 / 0.707 |
| 2 | 64 | per_butterfly_smem | barrett | 0.396 / 0.424 | 0.089 / 0.104 | 0.068 / 0.074 | 0.635 / 0.670 |
| 2 | 64 | per_butterfly_smem | montgomery | 0.397 / 0.414 | 0.089 / 0.107 | 0.061 / 0.067 | 0.629 / 0.679 |
| 2 | 256 | baseline | mod_q | 1.653 / 1.766 | 0.347 / 0.378 | 0.624 / 0.625 | 2.886 / 3.009 |
| 2 | 256 | per_key | mod_q | 1.660 / 1.733 | 0.773 / 0.835 | 11.575 / 11.583 | 14.120 / 14.311 |
| 2 | 256 | per_key | barrett | 1.639 / 1.768 | 0.764 / 0.845 | 8.041 / 8.056 | 10.549 / 10.740 |
| 2 | 256 | per_key | montgomery | 1.654 / 1.756 | 0.764 / 0.859 | 7.453 / 7.463 | 9.982 / 10.182 |
| 2 | 256 | per_poly | mod_q | 1.621 / 1.724 | 0.341 / 0.368 | 4.329 / 4.337 | 6.562 / 6.797 |
| 2 | 256 | per_poly | barrett | 1.634 / 1.750 | 0.336 / 0.386 | 3.331 / 3.338 | 5.598 / 5.756 |
| 2 | 256 | per_poly | montgomery | 1.613 / 1.751 | 0.338 / 0.380 | 3.141 / 3.147 | 5.375 / 5.616 |
| 2 | 256 | per_butterfly_smem | mod_q | 1.594 / 1.744 | 0.339 / 0.364 | 0.309 / 0.315 | 2.530 / 2.891 |
| 2 | 256 | per_butterfly_smem | barrett | 1.617 / 1.691 | 0.337 / 0.370 | 0.202 / 0.207 | 2.497 / 2.655 |
| 2 | 256 | per_butterfly_smem | montgomery | 1.631 / 1.680 | 0.334 / 0.383 | 0.171 / 0.174 | 2.410 / 2.493 |
| 2 | 1024 | baseline | mod_q | 6.603 / 6.937 | 1.396 / 1.545 | 3.664 / 3.689 | 13.532 / 14.037 |
| 2 | 1024 | per_key | mod_q | 6.543 / 6.938 | 3.140 / 3.258 | 11.660 / 11.665 | 21.472 / 21.834 |
| 2 | 1024 | per_key | barrett | 6.508 / 6.876 | 3.107 / 3.231 | 8.153 / 8.163 | 17.893 / 18.383 |
| 2 | 1024 | per_key | montgomery | 6.663 / 6.865 | 3.117 / 3.201 | 7.565 / 7.573 | 17.447 / 17.682 |
| 2 | 1024 | per_poly | mod_q | 6.458 / 6.912 | 1.347 / 1.464 | 4.558 / 4.565 | 13.976 / 14.698 |
| 2 | 1024 | per_poly | barrett | 6.677 / 7.129 | 1.364 / 1.430 | 3.612 / 3.671 | 13.588 / 13.905 |
| 2 | 1024 | per_poly | montgomery | 6.544 / 6.900 | 1.341 / 1.423 | 3.417 / 3.424 | 12.916 / 13.566 |
| 2 | 1024 | per_butterfly_smem | mod_q | 6.556 / 6.934 | 1.340 / 1.434 | 1.134 / 1.138 | 10.851 / 11.389 |
| 2 | 1024 | per_butterfly_smem | barrett | 6.545 / 8.902 | 1.369 / 1.570 | 0.924 / 0.977 | 10.719 / 13.922 |
| 2 | 1024 | per_butterfly_smem | montgomery | 6.594 / 8.746 | 1.368 / 1.622 | 0.886 / 0.937 | 10.530 / 13.320 |
| 2 | 4096 | baseline | mod_q | 26.699 / 27.315 | 5.602 / 5.811 | 23.623 / 24.222 | 66.390 / 67.352 |
| 2 | 4096 | per_key | mod_q | 26.491 / 27.511 | 12.743 / 13.309 | 17.820 / 23.723 | 57.569 / 63.670 |
| 2 | 4096 | per_key | barrett | 27.105 / 28.170 | 12.726 / 13.050 | 13.079 / 14.158 | 53.415 / 54.826 |
| 2 | 4096 | per_key | montgomery | 27.155 / 27.589 | 12.705 / 12.981 | 10.297 / 10.574 | 50.478 / 51.223 |
| 2 | 4096 | per_poly | mod_q | 27.028 / 28.677 | 5.530 / 5.841 | 29.995 / 30.208 | 72.957 / 76.506 |
| 2 | 4096 | per_poly | barrett | 26.870 / 27.515 | 5.556 / 5.849 | 27.875 / 28.073 | 70.582 / 71.901 |
| 2 | 4096 | per_poly | montgomery | 27.134 / 28.037 | 5.603 / 5.875 | 28.601 / 28.813 | 71.918 / 72.643 |
| 2 | 4096 | per_butterfly_smem | mod_q | 26.608 / 28.072 | 5.539 / 5.839 | 4.514 / 4.518 | 46.790 / 48.286 |
| 2 | 4096 | per_butterfly_smem | barrett | 26.579 / 27.662 | 5.564 / 5.947 | 6.402 / 7.364 | 48.760 / 50.302 |
| 2 | 4096 | per_butterfly_smem | montgomery | 26.862 / 30.892 | 5.489 / 6.157 | 6.269 / 6.272 | 48.923 / 53.428 |
| 3 | 1 | baseline | mod_q | 0.012 / 0.012 | 0.014 / 0.014 | 0.093 / 0.096 | 0.129 / 0.138 |
| 3 | 1 | per_key | mod_q | 0.012 / 0.015 | 0.038 / 0.046 | 23.656 / 23.857 | 23.721 / 23.935 |
| 3 | 1 | per_key | barrett | 0.012 / 0.017 | 0.034 / 0.045 | 15.440 / 15.451 | 15.502 / 15.525 |
| 3 | 1 | per_key | montgomery | 0.012 / 0.017 | 0.026 / 0.039 | 14.961 / 14.971 | 15.013 / 15.039 |
| 3 | 1 | per_poly | mod_q | 0.012 / 0.015 | 0.019 / 0.034 | 3.882 / 3.890 | 3.930 / 3.972 |
| 3 | 1 | per_poly | barrett | 0.012 / 0.015 | 0.017 / 0.033 | 2.843 / 2.853 | 2.884 / 2.912 |
| 3 | 1 | per_poly | montgomery | 0.012 / 0.021 | 0.016 / 0.030 | 2.659 / 2.666 | 2.697 / 2.734 |
| 3 | 1 | per_butterfly_smem | mod_q | 0.012 / 0.012 | 0.014 / 0.015 | 0.049 / 0.050 | 0.083 / 0.089 |
| 3 | 1 | per_butterfly_smem | barrett | 0.012 / 0.012 | 0.014 / 0.014 | 0.039 / 0.041 | 0.074 / 0.078 |
| 3 | 1 | per_butterfly_smem | montgomery | 0.012 / 0.012 | 0.014 / 0.016 | 0.037 / 0.038 | 0.072 / 0.074 |
| 3 | 16 | baseline | mod_q | 0.186 / 0.218 | 0.049 / 0.060 | 0.149 / 0.152 | 0.422 / 0.457 |
| 3 | 16 | per_key | mod_q | 0.188 / 0.229 | 0.082 / 0.092 | 23.788 / 23.800 | 24.088 / 24.168 |
| 3 | 16 | per_key | barrett | 0.189 / 0.233 | 0.074 / 0.113 | 16.411 / 16.418 | 16.705 / 16.762 |
| 3 | 16 | per_key | montgomery | 0.190 / 0.210 | 0.077 / 0.106 | 15.143 / 15.157 | 15.439 / 15.496 |
| 3 | 16 | per_poly | mod_q | 0.184 / 0.242 | 0.055 / 0.076 | 4.214 / 4.218 | 4.497 / 4.589 |
| 3 | 16 | per_poly | barrett | 0.190 / 0.210 | 0.055 / 0.096 | 3.221 / 3.227 | 3.513 / 3.561 |
| 3 | 16 | per_poly | montgomery | 0.184 / 0.243 | 0.054 / 0.065 | 3.028 / 3.038 | 3.308 / 3.377 |
| 3 | 16 | per_butterfly_smem | mod_q | 0.186 / 0.212 | 0.049 / 0.060 | 0.072 / 0.074 | 0.344 / 0.381 |
| 3 | 16 | per_butterfly_smem | barrett | 0.190 / 0.249 | 0.049 / 0.059 | 0.054 / 0.057 | 0.335 / 0.421 |
| 3 | 16 | per_butterfly_smem | montgomery | 0.186 / 0.230 | 0.049 / 0.065 | 0.050 / 0.052 | 0.327 / 0.379 |
| 3 | 64 | baseline | mod_q | 0.760 / 0.836 | 0.169 / 0.194 | 0.389 / 0.393 | 1.470 / 1.595 |
| 3 | 64 | per_key | mod_q | 0.769 / 0.969 | 0.232 / 0.267 | 24.130 / 24.149 | 25.224 / 25.399 |
| 3 | 64 | per_key | barrett | 0.762 / 0.825 | 0.226 / 0.274 | 16.707 / 16.715 | 17.788 / 17.917 |
| 3 | 64 | per_key | montgomery | 0.763 / 1.247 | 0.220 / 0.275 | 15.481 / 15.494 | 16.553 / 17.068 |
| 3 | 64 | per_poly | mod_q | 0.757 / 0.815 | 0.179 / 0.199 | 4.385 / 4.392 | 5.503 / 5.592 |
| 3 | 64 | per_poly | barrett | 0.749 / 0.785 | 0.170 / 0.190 | 3.393 / 3.399 | 4.481 / 4.548 |
| 3 | 64 | per_poly | montgomery | 0.757 / 0.833 | 0.171 / 0.201 | 3.191 / 3.205 | 4.282 / 4.370 |
| 3 | 64 | per_butterfly_smem | mod_q | 0.750 / 1.051 | 0.169 / 0.221 | 0.192 / 0.195 | 1.258 / 1.629 |
| 3 | 64 | per_butterfly_smem | barrett | 0.753 / 0.809 | 0.170 / 0.212 | 0.125 / 0.128 | 1.206 / 1.287 |
| 3 | 64 | per_butterfly_smem | montgomery | 0.760 / 0.842 | 0.171 / 0.222 | 0.109 / 0.112 | 1.200 / 1.332 |
| 3 | 256 | baseline | mod_q | 3.065 / 3.318 | 0.682 / 0.725 | 1.325 / 1.328 | 5.746 / 5.982 |
| 3 | 256 | per_key | mod_q | 3.065 / 3.238 | 0.860 / 0.960 | 24.325 / 24.334 | 28.359 / 28.612 |
| 3 | 256 | per_key | barrett | 3.080 / 3.201 | 0.844 / 0.876 | 16.871 / 16.880 | 20.900 / 21.032 |
| 3 | 256 | per_key | montgomery | 3.127 / 3.605 | 0.848 / 0.942 | 15.651 / 15.666 | 19.739 / 20.217 |
| 3 | 256 | per_poly | mod_q | 3.069 / 3.364 | 0.680 / 0.802 | 4.426 / 4.432 | 8.826 / 9.315 |
| 3 | 256 | per_poly | barrett | 3.028 / 3.150 | 0.679 / 0.753 | 3.419 / 3.425 | 7.763 / 7.986 |
| 3 | 256 | per_poly | montgomery | 3.032 / 3.303 | 0.670 / 0.749 | 3.220 / 3.231 | 7.591 / 7.923 |
| 3 | 256 | per_butterfly_smem | mod_q | 3.038 / 3.231 | 0.678 / 0.749 | 0.654 / 0.659 | 4.912 / 5.154 |
| 3 | 256 | per_butterfly_smem | barrett | 3.011 / 3.324 | 0.671 / 0.718 | 0.412 / 0.417 | 4.608 / 5.148 |
| 3 | 256 | per_butterfly_smem | montgomery | 3.027 / 3.357 | 0.670 / 0.738 | 0.355 / 0.358 | 4.657 / 5.123 |
| 3 | 1024 | baseline | mod_q | 12.155 / 13.377 | 2.793 / 2.913 | 10.657 / 10.967 | 29.741 / 31.373 |
| 3 | 1024 | per_key | mod_q | 12.319 / 13.199 | 3.268 / 3.419 | 24.617 / 24.626 | 40.317 / 41.196 |
| 3 | 1024 | per_key | barrett | 12.336 / 13.437 | 3.253 / 3.447 | 17.195 / 17.213 | 32.926 / 34.029 |
| 3 | 1024 | per_key | montgomery | 12.254 / 13.220 | 3.280 / 3.575 | 15.954 / 15.966 | 31.645 / 32.887 |
| 3 | 1024 | per_poly | mod_q | 12.219 / 12.541 | 2.765 / 2.841 | 6.272 / 6.284 | 25.275 / 25.859 |
| 3 | 1024 | per_poly | barrett | 12.243 / 12.830 | 2.756 / 2.890 | 6.216 / 6.236 | 25.223 / 25.981 |
| 3 | 1024 | per_poly | montgomery | 12.253 / 12.906 | 2.745 / 2.895 | 7.465 / 7.909 | 26.307 / 27.298 |
| 3 | 1024 | per_butterfly_smem | mod_q | 12.213 / 12.635 | 2.728 / 2.833 | 3.454 / 3.747 | 22.083 / 22.798 |
| 3 | 1024 | per_butterfly_smem | barrett | 12.227 / 12.722 | 2.746 / 3.081 | 2.489 / 2.662 | 21.338 / 21.993 |
| 3 | 1024 | per_butterfly_smem | montgomery | 12.418 / 13.023 | 2.737 / 2.908 | 2.582 / 2.732 | 21.468 / 22.496 |
| 3 | 4096 | baseline | mod_q | 48.824 / 53.358 | 11.214 / 11.484 | 34.749 / 35.576 | 114.327 / 120.471 |
| 3 | 4096 | per_key | mod_q | 49.456 / 51.279 | 13.388 / 13.912 | 34.830 / 36.195 | 97.828 / 100.148 |
| 3 | 4096 | per_key | barrett | 49.003 / 50.512 | 13.377 / 13.630 | 28.979 / 29.785 | 91.855 / 93.261 |
| 3 | 4096 | per_key | montgomery | 48.076 / 49.968 | 13.244 / 13.574 | 23.049 / 24.933 | 84.536 / 87.413 |
| 3 | 4096 | per_poly | mod_q | 48.806 / 49.717 | 11.081 / 11.535 | 182.338 / 182.774 | 261.849 / 263.500 |
| 3 | 4096 | per_poly | barrett | 49.488 / 51.521 | 11.136 / 11.471 | 175.048 / 175.749 | 255.272 / 258.564 |
| 3 | 4096 | per_poly | montgomery | 48.448 / 49.840 | 11.104 / 11.644 | 179.467 / 179.856 | 258.820 / 260.858 |
| 3 | 4096 | per_butterfly_smem | mod_q | 48.759 / 52.436 | 10.990 / 11.591 | 10.159 / 21.372 | 89.967 / 100.842 |
| 3 | 4096 | per_butterfly_smem | barrett | 48.450 / 49.582 | 11.042 / 11.505 | 16.411 / 16.415 | 95.073 / 96.821 |
| 3 | 4096 | per_butterfly_smem | montgomery | 48.193 / 50.139 | 11.106 / 11.484 | 13.944 / 13.948 | 92.544 / 94.872 |
| 4 | 1 | baseline | mod_q | 0.018 / 0.019 | 0.016 / 0.022 | 0.094 / 0.109 | 0.140 / 0.165 |
| 4 | 1 | per_key | mod_q | 0.019 / 0.025 | 0.041 / 0.046 | 40.663 / 40.672 | 40.739 / 40.756 |
| 4 | 1 | per_key | barrett | 0.018 / 0.019 | 0.034 / 0.040 | 26.530 / 26.547 | 26.594 / 26.616 |
| 4 | 1 | per_key | montgomery | 0.019 / 0.026 | 0.036 / 0.044 | 25.724 / 25.744 | 25.795 / 25.822 |
| 4 | 1 | per_poly | mod_q | 0.018 / 0.026 | 0.018 / 0.030 | 3.910 / 3.915 | 3.960 / 3.978 |
| 4 | 1 | per_poly | barrett | 0.018 / 0.019 | 0.018 / 0.031 | 2.867 / 2.873 | 2.914 / 2.933 |
| 4 | 1 | per_poly | montgomery | 0.019 / 0.027 | 0.018 / 0.031 | 2.689 / 2.699 | 2.737 / 2.772 |
| 4 | 1 | per_butterfly_smem | mod_q | 0.018 / 0.019 | 0.015 / 0.024 | 0.048 / 0.053 | 0.092 / 0.101 |
| 4 | 1 | per_butterfly_smem | barrett | 0.018 / 0.027 | 0.015 / 0.021 | 0.039 / 0.039 | 0.083 / 0.093 |
| 4 | 1 | per_butterfly_smem | montgomery | 0.019 / 0.024 | 0.015 / 0.027 | 0.037 / 0.037 | 0.082 / 0.100 |
| 4 | 16 | baseline | mod_q | 0.303 / 0.364 | 0.077 / 0.103 | 0.216 / 0.218 | 0.664 / 0.769 |
| 4 | 16 | per_key | mod_q | 0.299 / 0.342 | 0.086 / 0.105 | 40.876 / 40.895 | 41.300 / 41.367 |
| 4 | 16 | per_key | barrett | 0.299 / 0.318 | 0.079 / 0.091 | 28.165 / 28.176 | 28.574 / 28.609 |
| 4 | 16 | per_key | montgomery | 0.302 / 0.342 | 0.082 / 0.100 | 26.011 / 26.022 | 26.428 / 26.490 |
| 4 | 16 | per_poly | mod_q | 0.308 / 0.339 | 0.083 / 0.101 | 4.238 / 4.243 | 4.700 / 4.752 |
| 4 | 16 | per_poly | barrett | 0.302 / 0.326 | 0.078 / 0.102 | 3.242 / 3.248 | 3.693 / 3.760 |
| 4 | 16 | per_poly | montgomery | 0.302 / 0.342 | 0.081 / 0.099 | 3.051 / 3.057 | 3.508 / 3.561 |
| 4 | 16 | per_butterfly_smem | mod_q | 0.297 / 0.329 | 0.075 / 0.085 | 0.102 / 0.108 | 0.540 / 0.571 |
| 4 | 16 | per_butterfly_smem | barrett | 0.299 / 0.350 | 0.074 / 0.113 | 0.067 / 0.072 | 0.506 / 0.585 |
| 4 | 16 | per_butterfly_smem | montgomery | 0.301 / 0.318 | 0.076 / 0.082 | 0.060 / 0.065 | 0.495 / 0.522 |
| 4 | 64 | baseline | mod_q | 1.181 / 1.244 | 0.278 / 0.288 | 0.629 / 0.634 | 2.295 / 2.398 |
| 4 | 64 | per_key | mod_q | 1.209 / 1.716 | 0.235 / 0.293 | 41.457 / 41.473 | 42.983 / 43.533 |
| 4 | 64 | per_key | barrett | 1.197 / 1.294 | 0.224 / 0.258 | 28.722 / 28.764 | 30.239 / 30.340 |
| 4 | 64 | per_key | montgomery | 1.195 / 1.280 | 0.225 / 0.258 | 26.604 / 26.633 | 28.115 / 28.306 |
| 4 | 64 | per_poly | mod_q | 1.189 / 1.370 | 0.285 / 0.311 | 4.300 / 4.306 | 6.012 / 6.182 |
| 4 | 64 | per_poly | barrett | 1.196 / 1.268 | 0.283 / 0.332 | 3.302 / 3.305 | 5.011 / 5.114 |
| 4 | 64 | per_poly | montgomery | 1.165 / 1.248 | 0.281 / 0.310 | 3.107 / 3.112 | 4.775 / 4.942 |
| 4 | 64 | per_butterfly_smem | mod_q | 1.186 / 1.238 | 0.274 / 0.321 | 0.307 / 0.309 | 1.983 / 2.077 |
| 4 | 64 | per_butterfly_smem | barrett | 1.195 / 1.323 | 0.283 / 0.315 | 0.195 / 0.199 | 1.887 / 2.074 |
| 4 | 64 | per_butterfly_smem | montgomery | 1.206 / 1.451 | 0.279 / 0.306 | 0.169 / 0.174 | 1.868 / 2.141 |
| 4 | 256 | baseline | mod_q | 4.821 / 5.246 | 1.111 / 1.229 | 2.311 / 2.315 | 9.103 / 9.623 |
| 4 | 256 | per_key | mod_q | 4.785 / 5.091 | 0.841 / 0.883 | 41.814 / 41.832 | 47.536 / 47.860 |
| 4 | 256 | per_key | barrett | 4.901 / 5.188 | 0.842 / 0.935 | 29.004 / 29.048 | 34.864 / 35.210 |
| 4 | 256 | per_key | montgomery | 4.797 / 4.993 | 0.839 / 0.881 | 26.878 / 26.906 | 32.618 / 32.884 |
| 4 | 256 | per_poly | mod_q | 4.779 / 5.042 | 1.108 / 1.218 | 4.554 / 4.564 | 11.303 / 11.639 |
| 4 | 256 | per_poly | barrett | 4.812 / 5.324 | 1.116 / 1.208 | 3.614 / 3.626 | 10.427 / 11.230 |
| 4 | 256 | per_poly | montgomery | 4.961 / 5.703 | 1.131 / 1.188 | 3.416 / 3.422 | 10.437 / 11.256 |
| 4 | 256 | per_butterfly_smem | mod_q | 4.755 / 7.182 | 1.110 / 1.240 | 1.132 / 1.137 | 7.789 / 10.689 |
| 4 | 256 | per_butterfly_smem | barrett | 4.758 / 4.981 | 1.087 / 1.152 | 0.705 / 0.711 | 7.345 / 7.661 |
| 4 | 256 | per_butterfly_smem | montgomery | 4.936 / 6.615 | 1.137 / 1.332 | 0.611 / 0.618 | 7.643 / 9.654 |
| 4 | 1024 | baseline | mod_q | 19.182 / 20.323 | 4.617 / 4.952 | 17.933 / 19.363 | 48.246 / 50.720 |
| 4 | 1024 | per_key | mod_q | 19.567 / 20.202 | 3.370 / 3.526 | 42.245 / 42.252 | 65.325 / 66.012 |
| 4 | 1024 | per_key | barrett | 19.043 / 20.107 | 3.313 / 3.453 | 29.475 / 29.493 | 51.991 / 52.943 |
| 4 | 1024 | per_key | montgomery | 19.339 / 20.195 | 3.268 / 3.368 | 27.350 / 27.363 | 50.065 / 51.057 |
| 4 | 1024 | per_poly | mod_q | 18.899 / 21.794 | 4.585 / 5.121 | 30.262 / 30.583 | 61.071 / 65.514 |
| 4 | 1024 | per_poly | barrett | 19.337 / 20.174 | 4.618 / 4.765 | 27.947 / 28.276 | 58.943 / 59.945 |
| 4 | 1024 | per_poly | montgomery | 18.948 / 19.547 | 4.619 / 4.872 | 28.776 / 28.949 | 59.403 / 60.323 |
| 4 | 1024 | per_butterfly_smem | mod_q | 18.732 / 19.461 | 4.563 / 4.734 | 4.432 / 4.436 | 34.184 / 35.443 |
| 4 | 1024 | per_butterfly_smem | barrett | 19.344 / 20.043 | 4.570 / 4.763 | 4.754 / 5.195 | 34.869 / 36.158 |
| 4 | 1024 | per_butterfly_smem | montgomery | 19.432 / 19.907 | 4.563 / 4.753 | 5.269 / 5.761 | 35.865 / 36.819 |
| 4 | 4096 | baseline | mod_q | 75.773 / 77.968 | 18.333 / 19.499 | 68.939 / 72.625 | 193.557 / 201.501 |
| 4 | 4096 | per_key | mod_q | 77.815 / 82.738 | 13.345 / 13.818 | 64.245 / 65.425 | 155.462 / 161.064 |
| 4 | 4096 | per_key | barrett | 78.575 / 80.005 | 13.318 / 13.789 | 53.278 / 54.806 | 145.084 / 148.174 |
| 4 | 4096 | per_key | montgomery | 77.707 / 82.618 | 13.408 / 13.730 | 40.164 / 41.553 | 131.909 / 136.532 |
| 4 | 4096 | per_poly | mod_q | 77.869 / 79.407 | 18.518 / 18.991 | 332.250 / 332.624 | 459.357 / 461.435 |
| 4 | 4096 | per_poly | barrett | 78.256 / 80.254 | 18.589 / 19.178 | 345.220 / 345.962 | 473.178 / 475.671 |
| 4 | 4096 | per_poly | montgomery | 76.274 / 80.179 | 18.469 / 18.848 | 327.365 / 327.965 | 452.463 / 457.366 |
| 4 | 4096 | per_butterfly_smem | mod_q | 76.064 / 78.219 | 18.517 / 18.983 | 34.323 / 40.168 | 159.590 / 165.690 |
| 4 | 4096 | per_butterfly_smem | barrett | 77.428 / 80.267 | 18.669 / 19.355 | 28.895 / 28.897 | 155.978 / 159.883 |
| 4 | 4096 | per_butterfly_smem | montgomery | 75.919 / 77.347 | 18.561 / 18.936 | 24.574 / 24.578 | 149.658 / 152.012 |

### Result Set 2B: `new_results/study-stage3.csv` (`ntt_domain_gen`, ms)

All values are `median / p95` in milliseconds.

| k | Keys | Mapping | Reduction | Generation (GPU SampleNTT) | Transfer | Compute (GPU) | End-to-End |
|---:|---:|---|---|---:|---:|---:|---:|
| 2 | 1 | per_key | mod_q | 0.045 / 0.053 | 0.027 / 0.037 | 6.655 / 6.826 | 6.742 / 6.913 |
| 2 | 1 | per_key | barrett | 0.035 / 0.041 | 0.023 / 0.035 | 3.381 / 3.383 | 3.446 / 3.463 |
| 2 | 1 | per_key | montgomery | 0.035 / 0.041 | 0.024 / 0.034 | 3.097 / 3.099 | 3.164 / 3.181 |
| 2 | 1 | per_poly | mod_q | 0.035 / 0.041 | 0.023 / 0.041 | 2.736 / 2.738 | 2.802 / 2.823 |
| 2 | 1 | per_poly | barrett | 0.035 / 0.041 | 0.024 / 0.040 | 1.962 / 1.962 | 2.027 / 2.054 |
| 2 | 1 | per_poly | montgomery | 0.034 / 0.040 | 0.023 / 0.032 | 1.882 / 1.883 | 1.948 / 1.961 |
| 2 | 1 | per_butterfly_smem | mod_q | 0.033 / 0.035 | 0.022 / 0.026 | 0.034 / 0.035 | 0.096 / 0.105 |
| 2 | 1 | per_butterfly_smem | barrett | 0.033 / 0.036 | 0.022 / 0.028 | 0.028 / 0.029 | 0.090 / 0.104 |
| 2 | 1 | per_butterfly_smem | montgomery | 0.033 / 0.034 | 0.021 / 0.022 | 0.026 / 0.027 | 0.087 / 0.089 |
| 2 | 16 | per_key | mod_q | 0.045 / 0.053 | 0.043 / 0.060 | 4.971 / 4.973 | 5.075 / 5.113 |
| 2 | 16 | per_key | barrett | 0.045 / 0.053 | 0.040 / 0.057 | 3.547 / 3.548 | 3.646 / 3.680 |
| 2 | 16 | per_key | montgomery | 0.044 / 0.051 | 0.039 / 0.049 | 3.172 / 3.174 | 3.271 / 3.290 |
| 2 | 16 | per_poly | mod_q | 0.045 / 0.049 | 0.037 / 0.050 | 2.820 / 2.822 | 2.918 / 2.938 |
| 2 | 16 | per_poly | barrett | 0.045 / 0.047 | 0.037 / 0.051 | 2.105 / 2.106 | 2.203 / 2.229 |
| 2 | 16 | per_poly | montgomery | 0.044 / 0.049 | 0.035 / 0.043 | 1.972 / 1.973 | 2.067 / 2.079 |
| 2 | 16 | per_butterfly_smem | mod_q | 0.043 / 0.045 | 0.034 / 0.043 | 0.035 / 0.035 | 0.126 / 0.135 |
| 2 | 16 | per_butterfly_smem | barrett | 0.043 / 0.045 | 0.035 / 0.042 | 0.028 / 0.029 | 0.120 / 0.129 |
| 2 | 16 | per_butterfly_smem | montgomery | 0.043 / 0.044 | 0.035 / 0.040 | 0.027 / 0.027 | 0.118 / 0.126 |
| 2 | 64 | per_key | mod_q | 0.051 / 0.052 | 0.079 / 0.116 | 5.125 / 5.127 | 5.308 / 5.364 |
| 2 | 64 | per_key | barrett | 0.050 / 0.051 | 0.078 / 0.097 | 3.679 / 3.680 | 3.855 / 3.892 |
| 2 | 64 | per_key | montgomery | 0.050 / 0.051 | 0.076 / 0.091 | 3.301 / 3.303 | 3.473 / 3.491 |
| 2 | 64 | per_poly | mod_q | 0.050 / 0.051 | 0.076 / 0.086 | 2.984 / 2.988 | 3.158 / 3.172 |
| 2 | 64 | per_poly | barrett | 0.051 / 0.054 | 0.076 / 0.087 | 2.283 / 2.288 | 2.457 / 2.472 |
| 2 | 64 | per_poly | montgomery | 0.051 / 0.057 | 0.074 / 0.090 | 2.140 / 2.149 | 2.306 / 2.361 |
| 2 | 64 | per_butterfly_smem | mod_q | 0.050 / 0.051 | 0.073 / 0.091 | 0.047 / 0.049 | 0.209 / 0.233 |
| 2 | 64 | per_butterfly_smem | barrett | 0.050 / 0.051 | 0.072 / 0.089 | 0.034 / 0.035 | 0.195 / 0.211 |
| 2 | 64 | per_butterfly_smem | montgomery | 0.050 / 0.051 | 0.073 / 0.101 | 0.031 / 0.033 | 0.197 / 0.234 |
| 2 | 256 | per_key | mod_q | 0.055 / 0.059 | 0.215 / 0.236 | 5.161 / 5.161 | 5.606 / 5.645 |
| 2 | 256 | per_key | barrett | 0.054 / 0.059 | 0.212 / 0.236 | 3.702 / 3.703 | 4.135 / 4.165 |
| 2 | 256 | per_key | montgomery | 0.056 / 0.059 | 0.209 / 0.247 | 3.318 / 3.320 | 3.745 / 3.790 |
| 2 | 256 | per_poly | mod_q | 0.056 / 0.058 | 0.213 / 0.238 | 3.010 / 3.023 | 3.445 / 3.479 |
| 2 | 256 | per_poly | barrett | 0.056 / 0.060 | 0.210 / 0.232 | 2.310 / 2.319 | 2.726 / 2.772 |
| 2 | 256 | per_poly | montgomery | 0.057 / 0.059 | 0.209 / 0.235 | 2.163 / 2.173 | 2.569 / 2.629 |
| 2 | 256 | per_butterfly_smem | mod_q | 0.057 / 0.059 | 0.205 / 0.226 | 0.119 / 0.119 | 0.519 / 0.553 |
| 2 | 256 | per_butterfly_smem | barrett | 0.057 / 0.059 | 0.202 / 0.232 | 0.076 / 0.077 | 0.469 / 0.499 |
| 2 | 256 | per_butterfly_smem | montgomery | 0.057 / 0.059 | 0.210 / 0.239 | 0.068 / 0.069 | 0.472 / 0.512 |
| 2 | 1024 | per_key | mod_q | 0.116 / 0.120 | 0.783 / 0.829 | 5.253 / 5.257 | 6.857 / 7.010 |
| 2 | 1024 | per_key | barrett | 0.117 / 0.125 | 0.784 / 0.861 | 3.801 / 3.803 | 5.404 / 5.583 |
| 2 | 1024 | per_key | montgomery | 0.116 / 0.120 | 0.783 / 0.843 | 3.417 / 3.425 | 4.989 / 5.209 |
| 2 | 1024 | per_poly | mod_q | 0.119 / 0.124 | 0.778 / 0.858 | 3.021 / 3.029 | 4.568 / 4.857 |
| 2 | 1024 | per_poly | barrett | 0.118 / 0.123 | 0.769 / 0.853 | 2.317 / 2.324 | 3.812 / 4.153 |
| 2 | 1024 | per_poly | montgomery | 0.118 / 0.124 | 0.775 / 0.866 | 2.180 / 2.188 | 3.759 / 3.957 |
| 2 | 1024 | per_butterfly_smem | mod_q | 0.120 / 0.128 | 0.761 / 0.834 | 0.425 / 0.426 | 1.930 / 2.031 |
| 2 | 1024 | per_butterfly_smem | barrett | 0.120 / 0.129 | 0.748 / 0.783 | 0.268 / 0.269 | 1.716 / 1.856 |
| 2 | 1024 | per_butterfly_smem | montgomery | 0.118 / 0.129 | 0.858 / 1.003 | 0.238 / 0.239 | 1.935 / 2.228 |
| 2 | 4096 | per_key | mod_q | 0.313 / 0.317 | 2.767 / 2.977 | 6.379 / 6.408 | 13.145 / 13.851 |
| 2 | 4096 | per_key | barrett | 0.312 / 0.317 | 2.779 / 2.986 | 4.620 / 4.653 | 11.650 / 12.268 |
| 2 | 4096 | per_key | montgomery | 0.313 / 0.316 | 2.790 / 2.960 | 4.047 / 4.076 | 10.824 / 11.592 |
| 2 | 4096 | per_poly | mod_q | 0.327 / 0.336 | 2.773 / 2.936 | 5.383 / 5.463 | 12.203 / 12.726 |
| 2 | 4096 | per_poly | barrett | 0.321 / 0.328 | 2.750 / 2.908 | 5.163 / 5.272 | 11.869 / 12.185 |
| 2 | 4096 | per_poly | montgomery | 0.320 / 0.327 | 2.753 / 2.946 | 5.142 / 5.193 | 11.832 / 12.452 |
| 2 | 4096 | per_butterfly_smem | mod_q | 0.316 / 0.321 | 2.732 / 2.831 | 1.639 / 1.658 | 8.196 / 8.428 |
| 2 | 4096 | per_butterfly_smem | barrett | 0.311 / 0.319 | 2.698 / 2.854 | 1.017 / 1.018 | 7.238 / 7.916 |
| 2 | 4096 | per_butterfly_smem | montgomery | 0.313 / 0.320 | 2.723 / 2.949 | 0.895 / 0.897 | 7.289 / 8.057 |
| 3 | 1 | per_key | mod_q | 0.035 / 0.045 | 0.024 / 0.041 | 8.078 / 8.082 | 8.146 / 8.170 |
| 3 | 1 | per_key | barrett | 0.035 / 0.043 | 0.025 / 0.041 | 5.554 / 5.557 | 5.623 / 5.646 |
| 3 | 1 | per_key | montgomery | 0.034 / 0.044 | 0.025 / 0.042 | 5.104 / 5.108 | 5.173 / 5.202 |
| 3 | 1 | per_poly | mod_q | 0.034 / 0.040 | 0.024 / 0.040 | 2.867 / 2.868 | 2.933 / 2.954 |
| 3 | 1 | per_poly | barrett | 0.034 / 0.045 | 0.025 / 0.050 | 2.097 / 2.097 | 2.164 / 2.204 |
| 3 | 1 | per_poly | montgomery | 0.033 / 0.035 | 0.023 / 0.039 | 1.980 / 1.980 | 2.045 / 2.061 |
| 3 | 1 | per_butterfly_smem | mod_q | 0.033 / 0.034 | 0.023 / 0.026 | 0.036 / 0.036 | 0.099 / 0.103 |
| 3 | 1 | per_butterfly_smem | barrett | 0.033 / 0.034 | 0.022 / 0.024 | 0.029 / 0.029 | 0.091 / 0.099 |
| 3 | 1 | per_butterfly_smem | montgomery | 0.033 / 0.035 | 0.022 / 0.026 | 0.027 / 0.028 | 0.089 / 0.101 |
| 3 | 16 | per_key | mod_q | 0.050 / 0.064 | 0.043 / 0.065 | 8.171 / 8.174 | 8.283 / 8.322 |
| 3 | 16 | per_key | barrett | 0.051 / 0.057 | 0.042 / 0.065 | 5.861 / 5.863 | 5.973 / 6.006 |
| 3 | 16 | per_key | montgomery | 0.050 / 0.060 | 0.042 / 0.063 | 5.228 / 5.229 | 5.339 / 5.372 |
| 3 | 16 | per_poly | mod_q | 0.050 / 0.055 | 0.042 / 0.060 | 2.953 / 2.954 | 3.064 / 3.083 |
| 3 | 16 | per_poly | barrett | 0.050 / 0.059 | 0.041 / 0.063 | 2.220 / 2.222 | 2.330 / 2.371 |
| 3 | 16 | per_poly | montgomery | 0.050 / 0.052 | 0.041 / 0.048 | 2.071 / 2.072 | 2.181 / 2.196 |
| 3 | 16 | per_butterfly_smem | mod_q | 0.050 / 0.051 | 0.041 / 0.056 | 0.039 / 0.039 | 0.146 / 0.161 |
| 3 | 16 | per_butterfly_smem | barrett | 0.050 / 0.051 | 0.040 / 0.046 | 0.030 / 0.031 | 0.136 / 0.144 |
| 3 | 16 | per_butterfly_smem | montgomery | 0.050 / 0.053 | 0.039 / 0.045 | 0.029 / 0.029 | 0.134 / 0.141 |
| 3 | 64 | per_key | mod_q | 0.055 / 0.059 | 0.096 / 0.110 | 8.503 / 8.510 | 8.715 / 8.741 |
| 3 | 64 | per_key | barrett | 0.053 / 0.057 | 0.096 / 0.126 | 6.158 / 6.167 | 6.365 / 6.414 |
| 3 | 64 | per_key | montgomery | 0.053 / 0.059 | 0.094 / 0.104 | 5.503 / 5.506 | 5.711 / 5.726 |
| 3 | 64 | per_poly | mod_q | 0.053 / 0.062 | 0.092 / 0.126 | 3.174 / 3.176 | 3.383 / 3.426 |
| 3 | 64 | per_poly | barrett | 0.052 / 0.054 | 0.090 / 0.101 | 2.460 / 2.463 | 2.653 / 2.677 |
| 3 | 64 | per_poly | montgomery | 0.053 / 0.055 | 0.088 / 0.103 | 2.298 / 2.307 | 2.491 / 2.520 |
| 3 | 64 | per_butterfly_smem | mod_q | 0.052 / 0.053 | 0.085 / 0.102 | 0.058 / 0.059 | 0.241 / 0.258 |
| 3 | 64 | per_butterfly_smem | barrett | 0.052 / 0.054 | 0.085 / 0.099 | 0.039 / 0.040 | 0.223 / 0.238 |
| 3 | 64 | per_butterfly_smem | montgomery | 0.052 / 0.054 | 0.085 / 0.115 | 0.036 / 0.037 | 0.219 / 0.250 |
| 3 | 256 | per_key | mod_q | 0.075 / 0.078 | 0.308 / 0.333 | 8.552 / 8.557 | 9.238 / 9.293 |
| 3 | 256 | per_key | barrett | 0.075 / 0.079 | 0.305 / 0.327 | 6.184 / 6.188 | 6.854 / 6.894 |
| 3 | 256 | per_key | montgomery | 0.073 / 0.078 | 0.307 / 0.346 | 5.529 / 5.532 | 6.176 / 6.298 |
| 3 | 256 | per_poly | mod_q | 0.076 / 0.079 | 0.298 / 0.326 | 3.194 / 3.203 | 3.816 / 3.855 |
| 3 | 256 | per_poly | barrett | 0.076 / 0.079 | 0.288 / 0.328 | 2.474 / 2.476 | 3.076 / 3.135 |
| 3 | 256 | per_poly | montgomery | 0.076 / 0.079 | 0.295 / 0.329 | 2.314 / 2.320 | 2.921 / 2.974 |
| 3 | 256 | per_butterfly_smem | mod_q | 0.076 / 0.079 | 0.291 / 0.344 | 0.181 / 0.182 | 0.772 / 0.810 |
| 3 | 256 | per_butterfly_smem | barrett | 0.075 / 0.078 | 0.298 / 0.329 | 0.115 / 0.116 | 0.704 / 0.740 |
| 3 | 256 | per_butterfly_smem | montgomery | 0.075 / 0.079 | 0.297 / 0.352 | 0.102 / 0.103 | 0.696 / 0.762 |
| 3 | 1024 | per_key | mod_q | 0.197 / 0.200 | 1.047 / 1.174 | 8.765 / 8.772 | 11.082 / 11.300 |
| 3 | 1024 | per_key | barrett | 0.197 / 0.199 | 1.055 / 1.161 | 6.408 / 6.415 | 8.730 / 8.914 |
| 3 | 1024 | per_key | montgomery | 0.197 / 0.201 | 1.049 / 1.267 | 5.753 / 5.758 | 8.066 / 8.614 |
| 3 | 1024 | per_poly | mod_q | 0.197 / 0.201 | 1.031 / 1.076 | 3.363 / 3.370 | 5.561 / 5.696 |
| 3 | 1024 | per_poly | barrett | 0.197 / 0.203 | 1.016 / 1.084 | 2.698 / 2.720 | 4.836 / 4.942 |
| 3 | 1024 | per_poly | montgomery | 0.197 / 0.203 | 1.125 / 1.278 | 2.535 / 2.555 | 4.967 / 5.351 |
| 3 | 1024 | per_butterfly_smem | mod_q | 0.196 / 0.202 | 1.017 / 1.094 | 0.653 / 0.654 | 2.769 / 3.086 |
| 3 | 1024 | per_butterfly_smem | barrett | 0.197 / 0.201 | 1.007 / 1.096 | 0.413 / 0.414 | 2.534 / 2.672 |
| 3 | 1024 | per_butterfly_smem | montgomery | 0.198 / 0.203 | 1.000 / 1.078 | 0.367 / 0.367 | 2.428 / 2.551 |
| 3 | 4096 | per_key | mod_q | 0.971 / 0.993 | 4.243 / 4.423 | 10.893 / 11.039 | 21.560 / 21.835 |
| 3 | 4096 | per_key | barrett | 0.972 / 0.996 | 4.095 / 4.316 | 8.074 / 8.176 | 18.245 / 18.632 |
| 3 | 4096 | per_key | montgomery | 0.972 / 0.990 | 4.164 / 4.375 | 7.118 / 7.328 | 17.470 / 18.007 |
| 3 | 4096 | per_poly | mod_q | 0.952 / 0.973 | 4.304 / 4.528 | 11.909 / 12.307 | 22.615 / 23.400 |
| 3 | 4096 | per_poly | barrett | 0.954 / 0.979 | 4.191 / 4.441 | 11.669 / 12.072 | 22.039 / 22.489 |
| 3 | 4096 | per_poly | montgomery | 0.951 / 0.980 | 4.279 / 4.442 | 11.385 / 11.835 | 21.934 / 22.511 |
| 3 | 4096 | per_butterfly_smem | mod_q | 0.969 / 0.984 | 4.192 / 4.374 | 2.596 / 2.644 | 12.957 / 13.365 |
| 3 | 4096 | per_butterfly_smem | barrett | 0.979 / 0.995 | 4.126 / 4.379 | 1.606 / 1.607 | 11.631 / 12.043 |
| 3 | 4096 | per_butterfly_smem | montgomery | 0.977 / 0.993 | 4.176 / 4.394 | 1.417 / 1.417 | 11.639 / 11.965 |
| 4 | 1 | per_key | mod_q | 0.038 / 0.043 | 0.033 / 0.044 | 11.696 / 11.803 | 11.781 / 11.882 |
| 4 | 1 | per_key | barrett | 0.036 / 0.043 | 0.030 / 0.056 | 8.103 / 8.106 | 8.180 / 8.206 |
| 4 | 1 | per_key | montgomery | 0.035 / 0.040 | 0.027 / 0.035 | 7.408 / 7.412 | 7.485 / 7.496 |
| 4 | 1 | per_poly | mod_q | 0.035 / 0.040 | 0.025 / 0.044 | 3.001 / 3.002 | 3.069 / 3.094 |
| 4 | 1 | per_poly | barrett | 0.034 / 0.040 | 0.024 / 0.034 | 2.223 / 2.224 | 2.290 / 2.304 |
| 4 | 1 | per_poly | montgomery | 0.035 / 0.041 | 0.025 / 0.036 | 2.079 / 2.080 | 2.147 / 2.163 |
| 4 | 1 | per_butterfly_smem | mod_q | 0.033 / 0.034 | 0.023 / 0.032 | 0.037 / 0.037 | 0.100 / 0.110 |
| 4 | 1 | per_butterfly_smem | barrett | 0.033 / 0.035 | 0.023 / 0.028 | 0.030 / 0.031 | 0.093 / 0.099 |
| 4 | 1 | per_butterfly_smem | montgomery | 0.033 / 0.035 | 0.023 / 0.024 | 0.028 / 0.029 | 0.092 / 0.099 |
| 4 | 16 | per_key | mod_q | 0.051 / 0.068 | 0.059 / 0.075 | 11.881 / 11.886 | 12.033 / 12.064 |
| 4 | 16 | per_key | barrett | 0.053 / 0.071 | 0.060 / 0.096 | 8.572 / 8.577 | 8.725 / 8.806 |
| 4 | 16 | per_key | montgomery | 0.051 / 0.061 | 0.051 / 0.077 | 7.684 / 7.687 | 7.821 / 7.863 |
| 4 | 16 | per_poly | mod_q | 0.055 / 0.071 | 0.063 / 0.094 | 3.084 / 3.086 | 3.236 / 3.274 |
| 4 | 16 | per_poly | barrett | 0.051 / 0.055 | 0.047 / 0.058 | 2.340 / 2.341 | 2.458 / 2.475 |
| 4 | 16 | per_poly | montgomery | 0.050 / 0.057 | 0.047 / 0.056 | 2.170 / 2.171 | 2.290 / 2.307 |
| 4 | 16 | per_butterfly_smem | mod_q | 0.050 / 0.051 | 0.046 / 0.055 | 0.041 / 0.041 | 0.157 / 0.165 |
| 4 | 16 | per_butterfly_smem | barrett | 0.050 / 0.051 | 0.045 / 0.055 | 0.032 / 0.033 | 0.147 / 0.156 |
| 4 | 16 | per_butterfly_smem | montgomery | 0.050 / 0.051 | 0.045 / 0.060 | 0.029 / 0.030 | 0.146 / 0.160 |
| 4 | 64 | per_key | mod_q | 0.054 / 0.060 | 0.131 / 0.158 | 12.355 / 12.361 | 12.635 / 12.677 |
| 4 | 64 | per_key | barrett | 0.053 / 0.059 | 0.128 / 0.179 | 8.997 / 9.001 | 9.265 / 9.339 |
| 4 | 64 | per_key | montgomery | 0.054 / 0.061 | 0.123 / 0.147 | 8.047 / 8.049 | 8.303 / 8.357 |
| 4 | 64 | per_poly | mod_q | 0.053 / 0.055 | 0.116 / 0.135 | 3.303 / 3.307 | 3.545 / 3.567 |
| 4 | 64 | per_poly | barrett | 0.053 / 0.056 | 0.115 / 0.129 | 2.571 / 2.574 | 2.807 / 2.828 |
| 4 | 64 | per_poly | montgomery | 0.053 / 0.055 | 0.115 / 0.145 | 2.395 / 2.404 | 2.631 / 2.681 |
| 4 | 64 | per_butterfly_smem | mod_q | 0.052 / 0.059 | 0.110 / 0.127 | 0.077 / 0.078 | 0.306 / 0.325 |
| 4 | 64 | per_butterfly_smem | barrett | 0.052 / 0.059 | 0.110 / 0.133 | 0.050 / 0.051 | 0.274 / 0.294 |
| 4 | 64 | per_butterfly_smem | montgomery | 0.052 / 0.053 | 0.109 / 0.138 | 0.045 / 0.046 | 0.265 / 0.296 |
| 4 | 256 | per_key | mod_q | 0.116 / 0.122 | 0.427 / 0.451 | 12.451 / 12.456 | 13.346 / 13.392 |
| 4 | 256 | per_key | barrett | 0.117 / 0.120 | 0.402 / 0.467 | 9.059 / 9.064 | 9.896 / 9.999 |
| 4 | 256 | per_key | montgomery | 0.116 / 0.119 | 0.395 / 0.435 | 8.112 / 8.115 | 8.930 / 8.988 |
| 4 | 256 | per_poly | mod_q | 0.116 / 0.120 | 0.393 / 0.428 | 3.330 / 3.343 | 4.130 / 4.170 |
| 4 | 256 | per_poly | barrett | 0.116 / 0.120 | 0.389 / 0.473 | 2.593 / 2.603 | 3.394 / 3.477 |
| 4 | 256 | per_poly | montgomery | 0.116 / 0.120 | 0.387 / 0.445 | 2.430 / 2.445 | 3.230 / 3.283 |
| 4 | 256 | per_butterfly_smem | mod_q | 0.121 / 0.129 | 0.391 / 0.433 | 0.242 / 0.243 | 0.996 / 1.062 |
| 4 | 256 | per_butterfly_smem | barrett | 0.124 / 0.128 | 0.385 / 0.451 | 0.155 / 0.156 | 0.922 / 0.985 |
| 4 | 256 | per_butterfly_smem | montgomery | 0.120 / 0.128 | 0.388 / 0.421 | 0.138 / 0.139 | 0.910 / 0.962 |
| 4 | 1024 | per_key | mod_q | 0.313 / 0.316 | 1.478 / 1.597 | 12.816 / 12.821 | 16.048 / 16.360 |
| 4 | 1024 | per_key | barrett | 0.313 / 0.317 | 1.422 / 1.475 | 9.433 / 9.437 | 12.396 / 12.592 |
| 4 | 1024 | per_key | montgomery | 0.313 / 0.319 | 1.427 / 1.527 | 8.492 / 8.498 | 11.469 / 11.767 |
| 4 | 1024 | per_poly | mod_q | 0.319 / 0.325 | 1.396 / 1.446 | 3.633 / 3.682 | 6.518 / 6.742 |
| 4 | 1024 | per_poly | barrett | 0.318 / 0.321 | 1.401 / 1.505 | 2.912 / 2.932 | 5.783 / 6.025 |
| 4 | 1024 | per_poly | montgomery | 0.320 / 0.323 | 1.363 / 1.501 | 2.749 / 2.784 | 5.452 / 5.921 |
| 4 | 1024 | per_butterfly_smem | mod_q | 0.325 / 0.329 | 1.365 / 1.406 | 0.946 / 0.960 | 3.688 / 3.861 |
| 4 | 1024 | per_butterfly_smem | barrett | 0.319 / 0.324 | 1.342 / 1.442 | 0.584 / 0.594 | 3.262 / 3.619 |
| 4 | 1024 | per_butterfly_smem | montgomery | 0.314 / 0.317 | 1.337 / 1.396 | 0.512 / 0.512 | 3.180 / 3.329 |
| 4 | 4096 | per_key | mod_q | 1.448 / 1.753 | 5.696 / 5.913 | 16.257 / 22.929 | 30.037 / 36.864 |
| 4 | 4096 | per_key | barrett | 1.454 / 1.481 | 5.765 / 5.985 | 12.414 / 12.664 | 26.245 / 27.055 |
| 4 | 4096 | per_key | montgomery | 1.441 / 1.483 | 5.748 / 5.967 | 10.836 / 11.083 | 24.497 / 24.886 |
| 4 | 4096 | per_poly | mod_q | 1.547 / 1.645 | 5.929 / 6.242 | 26.193 / 26.722 | 40.773 / 41.513 |
| 4 | 4096 | per_poly | barrett | 1.559 / 1.634 | 5.921 / 6.154 | 25.090 / 25.438 | 39.610 / 40.180 |
| 4 | 4096 | per_poly | montgomery | 1.522 / 1.600 | 5.825 / 6.019 | 25.774 / 26.121 | 40.139 / 40.771 |
| 4 | 4096 | per_butterfly_smem | mod_q | 1.420 / 1.461 | 5.728 / 5.879 | 3.670 / 3.873 | 17.234 / 17.766 |
| 4 | 4096 | per_butterfly_smem | barrett | 1.430 / 1.452 | 5.668 / 5.900 | 2.265 / 2.329 | 15.741 / 16.106 |
| 4 | 4096 | per_butterfly_smem | montgomery | 1.438 / 1.477 | 5.709 / 5.944 | 2.003 / 2.016 | 15.616 / 16.139 |
