# QuantumShield Project Report

## 1. Aim

QuantumShield studies CPU, distributed-memory, and GPU parallelization of the core polynomial-ring arithmetic in NIST FIPS 203 (ML-KEM): batched matrix-vector multiplication `t = A·s + e` over $\mathbb{Z}_{3329}[X]/(X^{256}+1)$ for `k = 2, 3, 4` (ML-KEM-512, ML-KEM-768, ML-KEM-1024) and batch sizes `1, 16, 64, 256, 1024, 4096`, followed by a CUDA optimisation study (thread mapping, modular reduction, on-GPU `SampleNTT`) and FIPS 203 encapsulation key (`ek`) generation.

This is **ML-KEM public key (`ek`) generation only**, not a full ML-KEM implementation (no encapsulation/decapsulation), and is **not NIST certified**.

---

## 2. Mathematical Background

- **Ring & Modulus**: Polynomials live in $R_q = \mathbb{Z}_q[X]/(X^{256} + 1)$ with $q = 3329$.
- **FIPS 203 NTT**: With primitive 256th root of unity $\zeta = 17 \pmod{3329}$, the forward NTT maps $f \in R_q$ to $\hat{f} \in T_q = \prod_{i=0}^{127} \mathbb{Z}_q[X]/(X^2 - \zeta^{2\cdot\text{br}_7(i)+1})$ across 7 Gentleman-Sande/Cooley-Tukey butterfly layers (`length = 128, 64, ..., 2`).
- **Base Multiplication & Inverse NTT**: Degree-1 pairs $(a_0 + a_1 X)(b_0 + b_1 X) \bmod (X^2 - \gamma_i)$ are multiplied elementwise in $T_q$, and the inverse NTT reverses the 7 layers (`length = 2, 4, ..., 128`) followed by scaling by $128^{-1} \bmod 3329 = 3303$.
- **Modular Reductions Studied (Stage 2)**:
  - `% q`: valid over `[INT64_MIN, INT64_MAX]`, output `[0, 3328]`.
  - **Barrett** ($\lfloor 2^{26}/3329 \rfloor = 20158$): valid over `[-67108863, 67108863]`, output `[0, 3328]`.
  - **Montgomery** ($R = 2^{16} = 65536$, $-q^{-1} \bmod 2^{16} = 3327$, $R^2 \bmod q = 1353$): valid over `[0, 218169343]`, output `[0, 3328]`.
- **ML-KEM `ek` Generation (`K-PKE.KeyGen` / `ML-KEM.KeyGen_internal`)**:
  - $(\rho, \sigma) = \text{SHA3-512}(d \| k)$
  - $\hat{A}[i][j] = \text{SampleNTT}(\rho \| j \| i)$ using $\text{SHAKE128}$ (rate 168 bytes, rejecting 12-bit candidates $\ge 3329$)
  - $s[i], e[i] = \text{SamplePolyCBD}_\eta(\text{SHAKE256}(\sigma \| N))$ with $\eta = 3$ for $k=2$ and $\eta = 2$ for $k \in \{3, 4\}$
  - $\hat{t} = \hat{A} \circ \text{NTT}(s) + \text{NTT}(e)$
  - $\text{ek} = \text{ByteEncode}_{12}(\hat{t}) \| \rho$ (`800`, `1184`, and `1568` bytes for `k = 2, 3, 4`).

---

## 3. Architecture & Folder Structure

- `include/` — Public C headers (`qs_params.h`, `qs_types.h`, `qs_math.h`, `qs_poly.h`, `qs_ntt.h`, `qs_matvec.h`, `qs_cuda.h`, `qs_stage1.h`, `qs_stage2.h`, `qs_stage3.h`, `qs_mlkem_ek.h`).
- `src/` — Pure C11 host implementations:
  - `src/math/` (`qs_math.c`, `qs_poly.c`, `qs_matvec.c`, `qs_matvec_mpi.c`, `qs_matvec_mpi_cuda.c`, `qs_matvec_openacc.c`)
  - `src/ntt/` (`qs_ntt.c`)
  - `src/symmetric/` (`qs_shake128.c`, `qs_sha3.c`)
  - `src/sampling/` (`qs_sample_ntt.c`)
  - `src/mlkem/` (`qs_mlkem_ek.c`)
- `cuda/` — CUDA `.cu` / `.cuh` kernels:
  - Baseline: `cuda/math/`, `cuda/ntt/`, `cuda/kernels/`, `cuda/runtime/`
  - Optimisation study: `cuda/stage1/`, `cuda/stage2/`, `cuda/stage3/`, `cuda/stage4/`
- `tests/` — C/C++/CUDA correctness tests and `tests/test_vectors/mlkem_acvp_vectors.h` (75 official NIST ACVP vectors).
- `benchmarks/` — `matvec_benchmark.c`, `cuda_benchmark.cu`, `study_benchmark.c`, `mlkem_ek_benchmark.c`.
- `tools/` — Build/run scripts (`run_all.sh`, `run_openacc.sh`, `run_study.sh`, `kaggle_setup.sh`, `clone_to_kaggle.sh`) and C report generators.
- `final_results/` & `new_results/` — Recorded CSVs and `run_all.log`.
- `ui/` — Plain-JS/Canvas web interface (`index.html`, `src/*.js`, `gen_*.c`, `*_data.js`).

Figure 1 shows the overall system architecture from headers and C/CUDA kernels through the benchmark runners and C report/UI generators.

```mermaid
flowchart LR
  INC["include/ Public C APIs"] --> CPU["src/ C11 CPU, OpenMP, MPI, ML-KEM ek"]
  INC --> GPU["cuda/ Baseline & Study Stage 1-4"]
  CPU --> BENCH["benchmarks/ matvec, study, mlkem_ek"]
  GPU --> BENCH
  BENCH --> CSV["final_results/ & new_results/ CSVs"]
  CSV --> CGEN["tools/ & ui/ C Generators"]
  CGEN --> OUT["PROJECT_REPORT.md, report_assets/, ui/"]
```
**Figure 1.** System architecture connecting `include/`, `src/`, `cuda/`, `benchmarks/`, recorded CSVs, and C-generated report/UI outputs.

---

## 4. Implementations & Parallelization

1. **Serial C** (`qs_matvec_ntt` in `src/math/qs_matvec.c`): Loops sequentially over keys, rows, and columns.
2. **OpenMP** (`qs_matvec_ntt_openmp` in `src/math/qs_matvec.c`): `#pragma omp parallel for schedule(static)` distributes independent keys across CPU threads (`1, 2, 4, 8`).
3. **MPI** (`qs_matvec_ntt_mpi` in `src/math/qs_matvec_mpi.c`): Rank 0 scatters whole keys via `MPI_Scatterv`, each rank computes its slice on CPU, and `MPI_Gatherv` collects results.
4. **CUDA Baseline** (`qs_cuda_matvec_ntt` in `cuda/runtime/matvec.cu`): Packs `[left | right | error]` on host, uploads once, launches batched `<<<batch, 128>>>` kernels per NTT layer (7 separate launches per transform), base-mul, INTT, and `<<<row_polys, 256>>>` poly-add, then downloads.
5. **MPI+CUDA** (`qs_matvec_ntt_mpi_cuda` in `src/math/qs_matvec_mpi_cuda.c`): Each MPI rank binds to a local GPU (`rank % device_count`), receives scattered keys, calls `qs_cuda_matvec_ntt`, and gathers to Rank 0.
6. **OpenACC** (`qs_matvec_openacc` in `src/math/qs_matvec_openacc.c`): Directive-based GPU offload (`#pragma acc data` + `parallel loop` over `(key, row, col)` and `(key, row, coeff)`).
7. **GPU Optimisation Study** (`cuda/stage1/`, `cuda/stage2/`, `cuda/stage3/`):
   - **Mappings**: `per_key` (1 thread/key, $k^2+k$ forward NTTs), `per_poly` (1 thread/poly, $2k^2$ forward NTTs), `per_butterfly_smem` (128 threads/block in `__shared__ int16_t[256]` with `__syncthreads()` between all 7 layers, $2k^2$ forward NTTs).
   - **Reductions**: `mod_q`, `barrett`, `montgomery` (all using the same per-thread `modular_power` twiddle method).
   - **Stage 3 (`ntt_domain_gen`)**: One CUDA thread per `A[i][j]` entry runs Keccak-f[1600] + `SampleNTT`, then computes `NTT(s)`, `NTT(e)`, and `A o s + e` in NTT domain (never applying forward NTT to `A`).
8. **ML-KEM `ek` Generation** (`src/mlkem/qs_mlkem_ek.c`):
   - `serial_ek`: CPU `SHA3-512` + `SHAKE256`/`CBD` -> CPU `SampleNTT` + `NTT`/`matvec` -> CPU `ByteEncode12`.
   - `openmp_ek`: OpenMP parallelizes all 3 phases across `1, 2, 4, 8` threads.
   - `cuda_ek`: Single-thread CPU hash/sample + GPU Stage 3 (`per_butterfly_smem`, `mod_q`) + single-thread CPU `ByteEncode12`.
   - `cuda_ek_omp`: OpenMP (`1, 2, 4, 8` threads) parallelizes CPU hash/sample and `ByteEncode12`, with GPU Stage 3 for `SampleNTT` + `NTT` + `matvec`.

Figures 2–6 illustrate the core algorithmic and parallelization structures verified against the source code.

```mermaid
flowchart LR
  LO["lo"] -->|"Forward: + zeta*hi mod 3329"| FLO["lo' = lo + prod"]
  HI["hi"] -->|"zeta = 17^br7(idx)"| FHI["hi' = lo - prod"]
  ILO["lo (inv)"] -->|"+ hi"| ILO2["lo' = lo + hi"]
  IHI["hi (inv)"] -->|"zeta*(hi - lo)"| IHI2["hi' = zeta*(hi - lo)"]
  ILO2 --> SCALE["Final step (all 256 coeffs): * 3303 mod 3329"]
  IHI2 --> SCALE
```
**Figure 2.** FIPS 203 forward Cooley-Tukey and inverse Gentleman-Sande NTT butterflies (`src/ntt/qs_ntt.c`, `cuda/stage1/ntt_mappings_detail.cuh`).

```mermaid
sequenceDiagram
  participant R0 as Rank 0
  participant RK as Ranks 0..P-1
  R0->>RK: MPI_Scatterv (whole keys)
  Note over RK: Each rank runs qs_matvec_ntt on its slice
  RK->>R0: MPI_Gatherv (results)
```
**Figure 3.** MPI scatter/gather key distribution (`src/math/qs_matvec_mpi.c`).

```mermaid
flowchart TB
  R["MPI Rank r"] --> DEV["cudaSetDevice(r % device_count)"]
  DEV --> SCAT["MPI_Scatterv key slice"]
  SCAT --> KRN["qs_cuda_matvec_ntt on local GPU"]
  KRN --> GATH["MPI_Gatherv to Rank 0"]
```
**Figure 4.** MPI+CUDA rank-to-GPU mapping (`src/math/qs_matvec_mpi_cuda.c`).

```mermaid
flowchart TB
  B["baseline: 1 block/poly, 7 separate <<<batch, 128>>> launches"]
  K["per_key: 1 thread/key <<<blocks, 64>>>, k^2+k fwd NTTs"]
  P["per_poly: 1 thread/poly <<<blocks, 128>>>, 2k^2 fwd NTTs (512B stride)"]
  S["per_butterfly_smem: 1 block/poly <<<batch, 128>>>, __shared__[256] + __syncthreads(), 2k^2 fwd NTTs"]
```
**Figure 5.** CUDA thread mappings compared in Stage 1 (`cuda/runtime/matvec.cu`, `cuda/stage1/ntt_mappings.cu`).

```mermaid
flowchart LR
  D["d (32B) || k"] --> G["CPU: SHA3-512 -> (rho, sigma)"]
  G --> CBD["CPU (OMP in cuda_ek_omp): SHAKE256 + SamplePolyCBD -> s, e"]
  CBD --> H2D["H2D: rho, s, e"]
  H2D --> SAMP["GPU: SampleNTT(rho||j||i) -> A_hat"]
  SAMP --> MV["GPU: NTT(s), NTT(e), t_hat = A_hat o s + e"]
  MV --> D2H["D2H: t_hat"]
  D2H --> ENC["CPU (OMP in cuda_ek_omp): ByteEncode12(t_hat) || rho -> ek"]
```
**Figure 6.** ML-KEM `ek` generation pipeline showing CPU and GPU stages (`src/mlkem/qs_mlkem_ek.c`, `cuda/stage3/sample_ntt.cu`).

---

## 5. Build, Test, and Run Commands

- **Mac (CPU-only)**:
  ```bash
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
  cmake --build build --parallel
  ctest --test-dir build -E mpi --output-on-failure
  ```
- **Kaggle (CUDA + OpenMP + MPI)**:
  ```bash
  git clone https://github.com/Nayuraikar/QuantumSheild.git /kaggle/working/QuantumSheild
  cd /kaggle/working/QuantumSheild
  bash tools/kaggle_setup.sh
  QS_RESULTS_DIR=results bash tools/run_all.sh
  bash tools/run_study.sh
  ```

---

## 6. Hardware, Compilers & Benchmark Method

- **Recorded Kaggle Hardware & Toolchains**:
  - `final_results/matvec-all-ranks1.csv`, `matvec-all-ranks2.csv` (`da00628`, `dirty=false`): `Intel(R) Xeon(R) CPU @ 2.00GHz` (4 logical cores), `GNU-13.3.0`, `Release`. (`final_results/run_all.log` also records `NVIDIA 13.0.88` `nvcc`).
  - `final_results/matvec-openacc.csv` (`da00628`, `dirty=unknown`): `Intel(R) Xeon(R) CPU @ 2.00GHz` (4 logical cores), `GCC-13` with `-fopenacc -foffload=nvptx-none`.
  - `new_results/study-stage1.csv`, `study-stage3.csv` (`e5e8862`, `dirty=false`): `Tesla T4` (CC `7.5`, CUDA runtime/driver `13000`), `Intel(R) Xeon(R) CPU @ 2.00GHz` (4 logical cores), `GNU-13.3.0`, `Release`.
  - `new_results/mlkem-ek.csv` (`5dd8006`, `dirty=false`): `Intel(R) Xeon(R) CPU @ 2.00GHz` (4 logical cores), `GNU-13.3.0`, `Release`; GPU model/CUDA version **not recorded** in `mlkem-ek.csv` schema. (The separate verification run in `new_results/acvp-5dd8006.log` on revision `5dd8006` lists `GPU 0: Tesla T4` and `GPU 1: Tesla T4`; that GPU comes from the verification run, not from the benchmark CSV.)
- **Benchmark Method**: 5 warm-ups, 30 measured repeats, reporting median and nearest-rank P95; correctness verified against serial C outside the timed loop.
- **Timed Stage Boundaries (verified from source)**:
  - `matvec_benchmark.c` (`final_results/`): `end_to_end` excludes `qs_matvec_generate`; `MPI` rows report `total` (`MPI_Scatterv` + compute + `MPI_Gatherv`).
  - `study_benchmark.c` (`study-stage1.csv`): `generation` = CPU `qs_matvec_generate`; `transfer` = H2D + D2H `cudaMemcpy`; `compute` = GPU `cudaEventElapsedTime`; `end_to_end` = CPU generation + host packing/unpacking + transfer + compute.
  - `study_benchmark.c` (`study-stage3.csv`): `generation` = GPU `sample_matrix_a_kernel`; `transfer` = H2D + D2H; `compute` = GPU `NTT(s)`, `NTT(e)`, `A o s + e`; `end_to_end` = host staging + transfer + generation + compute + unpacking.
  - `mlkem_ek_benchmark.c` (`mlkem-ek.csv`): `hash_sample` = CPU `SHA3-512` + `SHAKE256` + `SamplePolyCBD`; `matvec` = CPU `SampleNTT` + `NTT` + `A o s + e` (on CPU) or `gpu_gen + gpu_compute` (on CUDA); `transfer` = GPU H2D + D2H (`0` on CPU); `encoding` = CPU `ByteEncode12`; `end_to_end` = full wall-clock time. Synthetic seeded `d` inputs (`input_source=synthetic`).

---

## 7. Correctness Testing

- **Baseline**: `test_math`, `test_poly_ntt`, `test_matvec` (NTT vs schoolbook), `test_matvec_mpi`, `test_matvec_mpi_cuda`, `test_cuda` (passed on `da00628` in `final_results/run_all.log`).
- **Study**: `test_stage2_host` / `test_stage2_cuda` (exhaustive Barrett `[-67108863, 67108863]` and Montgomery `[0, 218169343]`), `test_stage1_host` / `test_stage1_cuda`, `test_stage3_host` / `test_stage3_cuda` (SHAKE128 NIST + multi-block vectors, `SampleNTT` byte-for-byte vs serial C).
- **ML-KEM `ek`**: `test_mlkem_ek` embeds all **75** official NIST ACVP `ML-KEM-keyGen-FIPS203` vectors (`25` per `k = 2, 3, 4`). In `new_results/acvp-5dd8006.log` (revision `5dd8006`, `GPU 0/1: Tesla T4`), `mlkem_ek_acvp_vectors` (`1/1`, `0.74 sec`) **passed**, matching all 75 ACVP vectors byte-for-byte in serial single-key mode and all 25 vectors per `k` (`k = 2, 3, 4`) in batch serial, batch OpenMP, batch CUDA (`per_key`, `per_poly`, `per_butterfly_smem`), and batch CUDA+OpenMP (`th=4`).

---

## 8. Analysis, Bugs Found & Fixed, Limitations & Future Work

- **Key Findings**:
  - In `final_results/`, OpenMP reaches about `2.4x` (`2.40x–2.41x`) at 4096 keys on 4 logical cores. MPI with 2 ranks reaches `1.86x–1.95x`, while 1 rank gives no speedup (`0.97x–0.99x`).
  - At 1 key, OpenACC (`3.816–6.799 ms`) is slower than Serial (`0.341–1.234 ms`). At `k=4`, 4096 keys, OpenACC (`44.477 ms`) beats CUDA (`80.848 ms`): CUDA has higher compute time (`39.126 ms` vs `31.710 ms`) and also spends time packing (`21.919 ms`) and unpacking (`1.590 ms`). These measurements came from separate benchmark runs (`matvec-openacc.csv` and `matvec-all-ranks1.csv`).
  - In `final_results/`, CUDA achieves `55.00x–64.63x` speedup over Serial at 4096 keys; OpenACC reaches `117.49x` at `k=4, 4096` keys.
  - In the optimisation study, `per_butterfly_smem` (single-kernel shared memory with `__syncthreads()`) reduces GPU compute to `4.514–34.323 ms` (`mod_q`) and `2.003 ms` at `k=4, 4096` keys in `ntt_domain_gen` (`montgomery`). `per_poly` compute slows to `182.338 ms` (`k=3`) and `332.250 ms` (`k=4`); as a hypothesis (not profiled with hardware counters), this is attributed to 512-byte-strided global-memory accesses and $2k^2$ forward NTTs. Montgomery is not faster in every case (e.g., `matvec_std` `per_butterfly_smem` `k=2, 4096`: `mod_q` `4.514 ms` vs `montgomery` `6.269 ms`).
  - In `mlkem-ek.csv` (`k=4, 4096`), single-thread `cuda_ek` (`133.992 ms`, `16.03x`) is bottlenecked by CPU `hash_sample` (`95.988 ms`) and `encoding` (`11.692 ms`); parallelizing those two CPU phases with OpenMP (`cuda_ek_omp`, 8 threads) cuts `end_to_end` to `76.234 ms` (`28.18x`).

Figures 7–18 present the C-generated performance plots for each workload separately.

- **Baseline `t = A·s + e` scaling and speedups**: Figures 7–9 show median end-to-end scaling across `1..4096` keys for `k = 2, 3, 4`, Figure 10 shows speedups at `4096` keys, and Figure 11 compares non-overlapping CUDA and OpenACC stage times at `4096` keys.

![Figure 7](report_assets/fig1_matvec_time_k2.svg)
**Figure 7.** `t = A·s + e` median time vs key count for `k = 2` (source: `final_results/matvec-all-ranks1.csv`, `matvec-all-ranks2.csv`, `matvec-openacc.csv`, rev `da00628`; 2-rank OpenMP rows excluded).

![Figure 8](report_assets/fig2_matvec_time_k3.svg)
**Figure 8.** `t = A·s + e` median time vs key count for `k = 3` (source: `final_results/matvec-all-ranks1.csv`, `matvec-all-ranks2.csv`, `matvec-openacc.csv`, rev `da00628`; 2-rank OpenMP rows excluded).

![Figure 9](report_assets/fig3_matvec_time_k4.svg)
**Figure 9.** `t = A·s + e` median time vs key count for `k = 4` (source: `final_results/matvec-all-ranks1.csv`, `matvec-all-ranks2.csv`, `matvec-openacc.csv`, rev `da00628`; 2-rank OpenMP rows excluded).

![Figure 10](report_assets/fig4_matvec_speedup_4096.svg)
**Figure 10.** `t = A·s + e` speedup relative to Serial at `4096` keys (source: `final_results/` CSVs, rev `da00628`).

![Figure 11](report_assets/fig5_cuda_vs_openacc_4096.svg)
**Figure 11.** CUDA vs OpenACC non-overlapping stage breakdown at `4096` keys (source: `final_results/matvec-all-ranks1.csv` and `matvec-openacc.csv`, rev `da00628`).

- **Optimisation study (separate workloads)**: Figure 12 shows GPU compute across mappings and reductions for `matvec_std`, and Figure 13 shows GPU compute for `ntt_domain_gen`.

![Figure 12](report_assets/fig6_study_matvec_std_4096.svg)
**Figure 12.** Optimisation study (`matvec_std`): GPU compute across mappings and reductions at `4096` keys (source: `new_results/study-stage1.csv`, rev `e5e8862`).

![Figure 13](report_assets/fig7_study_ntt_domain_4096.svg)
**Figure 13.** Optimisation study (`ntt_domain_gen`): GPU compute across mappings and reductions at `4096` keys (source: `new_results/study-stage3.csv`, rev `e5e8862`).

- **ML-KEM `ek` generation**: Figures 14–16 show end-to-end scaling for `k = 2, 3, 4`, Figure 17 shows the non-overlapping stacked stage breakdown at `4096` keys, and Figure 18 shows the effect of OpenMP thread count (`1..8`).

![Figure 14](report_assets/fig8_ek_time_k2.svg)
**Figure 14.** ML-KEM `ek` median end-to-end time vs key count for `k = 2` (source: `new_results/mlkem-ek.csv`, rev `5dd8006`, synthetic inputs).

![Figure 15](report_assets/fig9_ek_time_k3.svg)
**Figure 15.** ML-KEM `ek` median end-to-end time vs key count for `k = 3` (source: `new_results/mlkem-ek.csv`, rev `5dd8006`, synthetic inputs).

![Figure 16](report_assets/fig10_ek_time_k4.svg)
**Figure 16.** ML-KEM `ek` median end-to-end time vs key count for `k = 4` (source: `new_results/mlkem-ek.csv`, rev `5dd8006`, synthetic inputs).

![Figure 17](report_assets/fig11_ek_breakdown_4096.svg)
**Figure 17.** ML-KEM `ek` non-overlapping stage breakdown at `4096` keys (source: `new_results/mlkem-ek.csv`, rev `5dd8006`).

![Figure 18](report_assets/fig12_ek_threads_4096.svg)
**Figure 18.** ML-KEM `ek` thread count (`1, 2, 4, 8`) vs end-to-end time at `4096` keys (source: `new_results/mlkem-ek.csv`, rev `5dd8006`).
- **Bugs Found & Fixed**:
  1. `Stage1Workspace::d_results` in `cuda/stage1/ntt_mappings.cu` checked `g_ws.key_cap` after `ensure_buf` had already grown `key_cap`, causing out-of-bounds writes when `key_count` grew from `1` to `16`. Fixed with dedicated `*_cap` fields per buffer and explicit CUDA error reporting.
  2. `ui/index.html` pointed to `ui/` instead of `ui/src/`, and `ui/src/page_server.js` contained a stray `buildDashboard()` call. Both fixed.
- **Limitations & Future Work**:
  - CPU `SHA3-512`, `SHAKE256` + `SamplePolyCBD`, and `ByteEncode12` still run on CPU in `cuda_ek_omp`; offloading hashing/CBD/encoding to GPU is the next step to reduce the 38–51 ms CPU bottleneck at 4096 keys.
  - All MPI runs were performed on a single machine (4 logical cores); there are no multi-node results.
  - Full ML-KEM encapsulation/decapsulation (`Encaps`/`Decaps`) and multi-node MPI scaling remain future work.

---

## 9. Complete Recorded Results

> **Non-comparability notice**: Do not compare `final_results/` (`t = A·s + e`, excludes input generation), `study-stage1.csv` (includes CPU generation + host packing in `end_to_end`), `study-stage3.csv` (GPU `SampleNTT` + NTT-domain `A o s + e`), or `mlkem-ek.csv` (`SHA3-512` + `SHAKE256`/`CBD` + `SampleNTT` + `NTT` + `ByteEncode12`) directly. Each measures different work and timing boundaries.

### CSV Inventory

| File | Data Rows | `status=ok` Rows | Git Revision | Dirty |
|---|---:|---:|---|---|
| `final_results/matvec-all-ranks1.csv` | 12420 | 12420 | `da00628` | `false` |
| `final_results/matvec-all-ranks2.csv` | 12420 | 12420 | `da00628` | `false` |
| `final_results/matvec-openacc.csv` | 2160 | 2160 | `da00628` | `unknown` |
| `new_results/study-stage1.csv` | 720 | 720 | `e5e8862` | `false` |
| `new_results/study-stage3.csv` | 648 | 648 | `e5e8862` | `false` |
| `new_results/mlkem-ek.csv` | 27000 | 27000 | `5dd8006` | `false` |

### Result Set 1: Baseline `t = A*s + e` (`final_results/`, revision `da00628`, ms)

Source: `final_results/matvec-all-ranks1.csv` (Serial, OpenMP best, CUDA, MPI 1r, MPI+CUDA 1r), `final_results/matvec-all-ranks2.csv` (MPI 2r, MPI+CUDA 2r; OpenMP rows excluded due to 2-rank `mpirun` thread restriction), `final_results/matvec-openacc.csv` (OpenACC, `git_dirty=unknown`).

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

#### Baseline Speedup at 4096 Keys (relative to Serial median)

| k | OpenMP best | CUDA | MPI 1r | MPI+CUDA 1r | MPI 2r | MPI+CUDA 2r | OpenACC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.40x | 55.00x | 0.97x | 16.60x | 1.90x | 37.42x | 31.90x |
| 3 | 2.40x | 59.63x | 0.99x | 24.41x | 1.86x | 52.94x | 68.61x |
| 4 | 2.41x | 64.63x | 0.99x | 34.36x | 1.95x | 61.79x | 117.49x |

### Result Set 2A: Optimisation Study Stage 1 & 2 (`new_results/study-stage1.csv`, revision `e5e8862`, ms)

| k | Keys | Mapping | Reduction | Generation (CPU, med/p95) | Transfer (med/p95) | Compute (GPU, med/p95) | End-to-End (med/p95) |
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

### Result Set 2B: Optimisation Study Stage 3 (`new_results/study-stage3.csv`, revision `e5e8862`, ms)

| k | Keys | Mapping | Reduction | Generation (GPU SampleNTT, med/p95) | Transfer (med/p95) | Compute (GPU, med/p95) | End-to-End (med/p95) |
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

### Result Set 3: ML-KEM `ek` Generation (`new_results/mlkem-ek.csv`, revision `5dd8006`, synthetic inputs, ms)

| k | Keys | Method | Threads | Hash/Sample (med/p95) | Matvec (med/p95) | Transfer (med/p95) | Encoding (med/p95) | End-to-End (med/p95) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 1 | serial_ek | 1 | 0.019 / 0.024 | 0.171 / 0.185 | 0.000 / 0.000 | 0.001 / 0.001 | 0.192 / 0.207 |
| 2 | 1 | openmp_ek | 1 | 0.020 / 0.022 | 0.183 / 0.213 | 0.000 / 0.000 | 0.003 / 0.003 | 0.207 / 0.242 |
| 2 | 1 | openmp_ek | 2 | 0.023 / 0.023 | 0.181 / 0.198 | 0.000 / 0.000 | 0.004 / 0.009 | 0.209 / 0.231 |
| 2 | 1 | openmp_ek | 4 | 0.028 / 0.038 | 0.236 / 0.267 | 0.000 / 0.000 | 0.005 / 0.006 | 0.269 / 0.304 |
| 2 | 1 | openmp_ek | 8 | 0.100 / 0.193 | 0.299 / 0.412 | 0.000 / 0.000 | 0.089 / 0.135 | 0.492 / 0.705 |
| 2 | 1 | cuda_ek | 1 | 0.019 / 0.032 | 0.127 / 0.127 | 0.024 / 0.027 | 0.001 / 0.002 | 0.180 / 0.193 |
| 2 | 1 | cuda_ek_omp | 1 | 0.020 / 0.023 | 0.127 / 0.127 | 0.024 / 0.036 | 0.003 / 0.003 | 0.184 / 0.195 |
| 2 | 1 | cuda_ek_omp | 2 | 0.026 / 0.037 | 0.128 / 0.129 | 0.027 / 0.046 | 0.004 / 0.005 | 0.196 / 0.219 |
| 2 | 1 | cuda_ek_omp | 4 | 0.026 / 0.030 | 0.128 / 0.129 | 0.026 / 0.027 | 0.005 / 0.005 | 0.193 / 0.203 |
| 2 | 1 | cuda_ek_omp | 8 | 0.097 / 0.128 | 0.131 / 0.136 | 0.033 / 0.064 | 0.085 / 0.115 | 0.354 / 0.428 |
| 2 | 16 | serial_ek | 1 | 0.318 / 0.342 | 2.825 / 2.992 | 0.000 / 0.000 | 0.020 / 0.033 | 3.172 / 3.330 |
| 2 | 16 | openmp_ek | 1 | 0.322 / 0.361 | 2.920 / 3.017 | 0.000 / 0.000 | 0.022 / 0.028 | 3.276 / 3.390 |
| 2 | 16 | openmp_ek | 2 | 0.165 / 0.230 | 1.433 / 1.627 | 0.000 / 0.000 | 0.013 / 0.015 | 1.642 / 1.815 |
| 2 | 16 | openmp_ek | 4 | 0.152 / 0.178 | 1.132 / 1.275 | 0.000 / 0.000 | 0.013 / 0.016 | 1.300 / 1.446 |
| 2 | 16 | openmp_ek | 8 | 0.273 / 0.336 | 1.339 / 2.096 | 0.000 / 0.000 | 0.077 / 0.112 | 1.666 / 3.076 |
| 2 | 16 | cuda_ek | 1 | 0.303 / 0.333 | 0.188 / 0.188 | 0.039 / 0.048 | 0.020 / 0.024 | 0.569 / 0.597 |
| 2 | 16 | cuda_ek_omp | 1 | 0.312 / 0.375 | 0.188 / 0.196 | 0.040 / 0.062 | 0.022 / 0.033 | 0.581 / 0.689 |
| 2 | 16 | cuda_ek_omp | 2 | 0.163 / 0.211 | 0.188 / 0.190 | 0.038 / 0.051 | 0.014 / 0.031 | 0.423 / 0.478 |
| 2 | 16 | cuda_ek_omp | 4 | 0.162 / 0.199 | 0.189 / 0.201 | 0.040 / 0.053 | 0.014 / 0.017 | 0.427 / 0.472 |
| 2 | 16 | cuda_ek_omp | 8 | 0.233 / 0.292 | 0.195 / 0.207 | 0.048 / 0.072 | 0.093 / 0.130 | 0.591 / 0.679 |
| 2 | 64 | serial_ek | 1 | 1.282 / 1.430 | 11.418 / 11.737 | 0.000 / 0.000 | 0.084 / 0.106 | 12.804 / 13.120 |
| 2 | 64 | openmp_ek | 1 | 1.273 / 1.356 | 11.421 / 12.289 | 0.000 / 0.000 | 0.085 / 0.102 | 12.790 / 13.697 |
| 2 | 64 | openmp_ek | 2 | 0.645 / 0.721 | 5.765 / 6.150 | 0.000 / 0.000 | 0.045 / 0.092 | 6.476 / 6.814 |
| 2 | 64 | openmp_ek | 4 | 0.656 / 0.768 | 4.732 / 6.880 | 0.000 / 0.000 | 0.044 / 0.170 | 5.435 / 9.617 |
| 2 | 64 | openmp_ek | 8 | 0.719 / 0.876 | 4.762 / 5.392 | 0.000 / 0.000 | 0.104 / 0.204 | 5.582 / 6.350 |
| 2 | 64 | cuda_ek | 1 | 1.273 / 1.488 | 0.255 / 0.258 | 0.074 / 0.090 | 0.079 / 0.095 | 1.715 / 1.954 |
| 2 | 64 | cuda_ek_omp | 1 | 1.340 / 2.443 | 0.255 / 0.260 | 0.083 / 0.111 | 0.089 / 0.231 | 1.801 / 2.974 |
| 2 | 64 | cuda_ek_omp | 2 | 1.254 / 1.596 | 0.258 / 0.265 | 0.106 / 0.139 | 0.114 / 0.157 | 1.772 / 2.120 |
| 2 | 64 | cuda_ek_omp | 4 | 0.708 / 0.783 | 0.254 / 0.256 | 0.078 / 0.093 | 0.051 / 0.056 | 1.139 / 1.222 |
| 2 | 64 | cuda_ek_omp | 8 | 0.767 / 1.161 | 0.255 / 0.260 | 0.094 / 0.126 | 0.152 / 0.203 | 1.340 / 1.726 |
| 2 | 256 | serial_ek | 1 | 5.010 / 5.283 | 45.320 / 46.985 | 0.000 / 0.000 | 0.344 / 0.409 | 50.804 / 52.456 |
| 2 | 256 | openmp_ek | 1 | 5.143 / 5.674 | 45.970 / 47.363 | 0.000 / 0.000 | 0.359 / 0.501 | 51.404 / 53.364 |
| 2 | 256 | openmp_ek | 2 | 2.639 / 2.811 | 23.787 / 24.637 | 0.000 / 0.000 | 0.184 / 0.248 | 26.632 / 27.532 |
| 2 | 256 | openmp_ek | 4 | 2.521 / 2.744 | 18.849 / 19.857 | 0.000 / 0.000 | 0.176 / 0.200 | 21.551 / 23.019 |
| 2 | 256 | openmp_ek | 8 | 2.627 / 3.382 | 19.044 / 21.112 | 0.000 / 0.000 | 0.289 / 0.585 | 22.321 / 24.109 |
| 2 | 256 | cuda_ek | 1 | 5.146 / 5.404 | 0.452 / 0.456 | 0.211 / 0.243 | 0.348 / 0.391 | 6.310 / 6.627 |
| 2 | 256 | cuda_ek_omp | 1 | 5.079 / 5.381 | 0.452 / 0.454 | 0.213 / 0.244 | 0.337 / 0.406 | 6.234 / 6.519 |
| 2 | 256 | cuda_ek_omp | 2 | 2.619 / 2.865 | 0.452 / 0.455 | 0.210 / 0.245 | 0.173 / 0.277 | 3.614 / 3.888 |
| 2 | 256 | cuda_ek_omp | 4 | 2.493 / 2.623 | 0.451 / 0.457 | 0.211 / 0.223 | 0.176 / 0.207 | 3.478 / 3.657 |
| 2 | 256 | cuda_ek_omp | 8 | 2.574 / 3.334 | 0.454 / 0.457 | 0.218 / 0.255 | 0.290 / 0.395 | 3.727 / 4.880 |
| 2 | 1024 | serial_ek | 1 | 20.599 / 21.929 | 186.035 / 192.343 | 0.000 / 0.000 | 1.556 / 1.750 | 208.250 / 214.946 |
| 2 | 1024 | openmp_ek | 1 | 19.634 / 20.941 | 177.421 / 184.634 | 0.000 / 0.000 | 1.529 / 1.652 | 199.059 / 207.296 |
| 2 | 1024 | openmp_ek | 2 | 10.118 / 10.641 | 90.923 / 93.955 | 0.000 / 0.000 | 0.747 / 0.845 | 101.905 / 105.105 |
| 2 | 1024 | openmp_ek | 4 | 9.515 / 10.295 | 71.553 / 75.984 | 0.000 / 0.000 | 0.685 / 0.764 | 81.683 / 85.818 |
| 2 | 1024 | openmp_ek | 8 | 9.760 / 12.863 | 71.803 / 82.424 | 0.000 / 0.000 | 0.793 / 1.302 | 82.493 / 95.314 |
| 2 | 1024 | cuda_ek | 1 | 19.262 / 20.248 | 1.450 / 1.468 | 0.780 / 0.860 | 1.360 / 1.461 | 23.396 / 24.453 |
| 2 | 1024 | cuda_ek_omp | 1 | 19.704 / 20.578 | 1.451 / 1.464 | 0.833 / 0.906 | 1.388 / 1.504 | 24.024 / 25.150 |
| 2 | 1024 | cuda_ek_omp | 2 | 9.935 / 10.652 | 1.452 / 1.469 | 0.822 / 0.910 | 0.684 / 0.771 | 13.490 / 14.262 |
| 2 | 1024 | cuda_ek_omp | 4 | 9.721 / 10.472 | 1.453 / 1.468 | 0.784 / 0.863 | 0.688 / 0.780 | 13.351 / 14.011 |
| 2 | 1024 | cuda_ek_omp | 8 | 9.753 / 10.308 | 1.454 / 1.467 | 0.832 / 0.896 | 0.849 / 1.115 | 13.505 / 14.565 |
| 2 | 4096 | serial_ek | 1 | 77.234 / 83.790 | 695.684 / 735.767 | 0.000 / 0.000 | 6.104 / 6.627 | 778.364 / 825.351 |
| 2 | 4096 | openmp_ek | 1 | 75.952 / 80.449 | 683.588 / 718.351 | 0.000 / 0.000 | 6.048 / 6.467 | 765.381 / 801.747 |
| 2 | 4096 | openmp_ek | 2 | 39.166 / 41.083 | 352.385 / 357.620 | 0.000 / 0.000 | 3.084 / 3.304 | 394.348 / 401.852 |
| 2 | 4096 | openmp_ek | 4 | 41.670 / 43.057 | 310.836 / 320.290 | 0.000 / 0.000 | 3.068 / 3.947 | 356.169 / 365.353 |
| 2 | 4096 | openmp_ek | 8 | 38.137 / 40.851 | 284.248 / 308.851 | 0.000 / 0.000 | 2.914 / 3.773 | 326.717 / 352.748 |
| 2 | 4096 | cuda_ek | 1 | 77.575 / 85.502 | 5.217 / 5.224 | 2.789 / 3.016 | 6.065 / 6.620 | 96.341 / 103.998 |
| 2 | 4096 | cuda_ek_omp | 1 | 75.944 / 78.615 | 5.217 / 5.223 | 2.726 / 2.895 | 5.827 / 6.113 | 93.432 / 96.370 |
| 2 | 4096 | cuda_ek_omp | 2 | 38.445 / 39.741 | 5.217 / 5.224 | 2.703 / 2.843 | 2.877 / 3.167 | 52.607 / 54.057 |
| 2 | 4096 | cuda_ek_omp | 4 | 37.772 / 44.413 | 5.216 / 5.225 | 2.710 / 3.247 | 2.736 / 3.592 | 52.308 / 66.653 |
| 2 | 4096 | cuda_ek_omp | 8 | 37.849 / 39.987 | 5.218 / 5.223 | 2.739 / 2.853 | 2.961 / 3.283 | 52.356 / 54.308 |
| 3 | 1 | serial_ek | 1 | 0.016 / 0.019 | 0.297 / 0.358 | 0.000 / 0.000 | 0.002 / 0.002 | 0.315 / 0.379 |
| 3 | 1 | openmp_ek | 1 | 0.018 / 0.025 | 0.335 / 0.394 | 0.000 / 0.000 | 0.003 / 0.008 | 0.355 / 0.417 |
| 3 | 1 | openmp_ek | 2 | 0.018 / 0.027 | 0.312 / 0.376 | 0.000 / 0.000 | 0.004 / 0.005 | 0.336 / 0.410 |
| 3 | 1 | openmp_ek | 4 | 0.023 / 0.026 | 0.392 / 0.422 | 0.000 / 0.000 | 0.005 / 0.005 | 0.421 / 0.451 |
| 3 | 1 | openmp_ek | 8 | 0.099 / 0.131 | 0.433 / 0.491 | 0.000 / 0.000 | 0.075 / 0.127 | 0.605 / 0.729 |
| 3 | 1 | cuda_ek | 1 | 0.017 / 0.024 | 0.174 / 0.176 | 0.025 / 0.028 | 0.002 / 0.002 | 0.227 / 0.237 |
| 3 | 1 | cuda_ek_omp | 1 | 0.018 / 0.025 | 0.174 / 0.176 | 0.025 / 0.034 | 0.004 / 0.005 | 0.233 / 0.245 |
| 3 | 1 | cuda_ek_omp | 2 | 0.019 / 0.025 | 0.174 / 0.176 | 0.025 / 0.034 | 0.005 / 0.005 | 0.232 / 0.269 |
| 3 | 1 | cuda_ek_omp | 4 | 0.025 / 0.037 | 0.175 / 0.176 | 0.027 / 0.029 | 0.005 / 0.006 | 0.241 / 0.253 |
| 3 | 1 | cuda_ek_omp | 8 | 0.078 / 0.123 | 0.178 / 0.182 | 0.031 / 0.045 | 0.081 / 0.129 | 0.387 / 0.445 |
| 3 | 16 | serial_ek | 1 | 0.269 / 0.320 | 4.981 / 5.602 | 0.000 / 0.000 | 0.029 / 0.032 | 5.285 / 5.913 |
| 3 | 16 | openmp_ek | 1 | 0.262 / 0.311 | 4.974 / 5.251 | 0.000 / 0.000 | 0.030 / 0.035 | 5.268 / 5.540 |
| 3 | 16 | openmp_ek | 2 | 0.136 / 0.171 | 2.574 / 3.256 | 0.000 / 0.000 | 0.017 / 0.037 | 2.732 / 3.445 |
| 3 | 16 | openmp_ek | 4 | 0.128 / 0.158 | 1.997 / 2.258 | 0.000 / 0.000 | 0.017 / 0.027 | 2.145 / 2.402 |
| 3 | 16 | openmp_ek | 8 | 0.185 / 0.273 | 2.088 / 2.571 | 0.000 / 0.000 | 0.072 / 0.157 | 2.325 / 2.935 |
| 3 | 16 | cuda_ek | 1 | 0.269 / 0.287 | 0.230 / 0.231 | 0.042 / 0.045 | 0.028 / 0.030 | 0.585 / 0.609 |
| 3 | 16 | cuda_ek_omp | 1 | 0.272 / 0.314 | 0.230 / 0.231 | 0.042 / 0.051 | 0.032 / 0.046 | 0.599 / 0.636 |
| 3 | 16 | cuda_ek_omp | 2 | 0.140 / 0.192 | 0.230 / 0.240 | 0.044 / 0.073 | 0.018 / 0.035 | 0.464 / 0.515 |
| 3 | 16 | cuda_ek_omp | 4 | 0.135 / 0.151 | 0.230 / 0.231 | 0.044 / 0.048 | 0.017 / 0.019 | 0.450 / 0.473 |
| 3 | 16 | cuda_ek_omp | 8 | 0.197 / 0.266 | 0.234 / 0.238 | 0.052 / 0.066 | 0.099 / 0.145 | 0.614 / 0.669 |
| 3 | 64 | serial_ek | 1 | 1.023 / 1.193 | 19.745 / 20.988 | 0.000 / 0.000 | 0.116 / 0.139 | 20.889 / 22.193 |
| 3 | 64 | openmp_ek | 1 | 1.023 / 1.154 | 19.729 / 20.796 | 0.000 / 0.000 | 0.118 / 0.161 | 20.905 / 22.227 |
| 3 | 64 | openmp_ek | 2 | 0.540 / 0.628 | 10.271 / 10.890 | 0.000 / 0.000 | 0.063 / 0.073 | 10.886 / 11.491 |
| 3 | 64 | openmp_ek | 4 | 0.531 / 0.570 | 8.283 / 8.691 | 0.000 / 0.000 | 0.062 / 0.080 | 8.866 / 9.272 |
| 3 | 64 | openmp_ek | 8 | 0.592 / 0.776 | 8.366 / 9.068 | 0.000 / 0.000 | 0.114 / 0.173 | 9.104 / 9.850 |
| 3 | 64 | cuda_ek | 1 | 1.078 / 1.180 | 0.285 / 0.287 | 0.094 / 0.108 | 0.118 / 0.171 | 1.625 / 1.879 |
| 3 | 64 | cuda_ek_omp | 1 | 1.067 / 1.237 | 0.285 / 0.286 | 0.094 / 0.115 | 0.118 / 0.146 | 1.618 / 1.800 |
| 3 | 64 | cuda_ek_omp | 2 | 0.533 / 0.602 | 0.285 / 0.286 | 0.091 / 0.121 | 0.059 / 0.072 | 1.027 / 1.138 |
| 3 | 64 | cuda_ek_omp | 4 | 0.542 / 0.635 | 0.284 / 0.287 | 0.095 / 0.116 | 0.065 / 0.080 | 1.049 / 1.440 |
| 3 | 64 | cuda_ek_omp | 8 | 0.584 / 0.828 | 0.284 / 0.289 | 0.106 / 0.136 | 0.158 / 0.209 | 1.208 / 1.500 |
| 3 | 256 | serial_ek | 1 | 4.282 / 4.719 | 79.879 / 81.494 | 0.000 / 0.000 | 0.500 / 0.559 | 84.757 / 86.372 |
| 3 | 256 | openmp_ek | 1 | 4.235 / 4.859 | 80.146 / 94.910 | 0.000 / 0.000 | 0.499 / 0.780 | 84.833 / 99.763 |
| 3 | 256 | openmp_ek | 2 | 2.156 / 2.287 | 41.234 / 42.752 | 0.000 / 0.000 | 0.244 / 0.302 | 43.636 / 45.109 |
| 3 | 256 | openmp_ek | 4 | 2.172 / 2.432 | 33.684 / 37.631 | 0.000 / 0.000 | 0.251 / 0.290 | 36.108 / 40.245 |
| 3 | 256 | openmp_ek | 8 | 2.385 / 2.889 | 34.631 / 38.040 | 0.000 / 0.000 | 0.361 / 0.507 | 37.558 / 40.789 |
| 3 | 256 | cuda_ek | 1 | 4.284 / 4.695 | 0.674 / 0.680 | 0.296 / 0.319 | 0.460 / 0.631 | 5.916 / 6.420 |
| 3 | 256 | cuda_ek_omp | 1 | 4.287 / 4.808 | 0.675 / 0.680 | 0.296 / 0.329 | 0.488 / 0.543 | 5.927 / 6.519 |
| 3 | 256 | cuda_ek_omp | 2 | 2.111 / 2.339 | 0.674 / 0.680 | 0.291 / 0.316 | 0.240 / 0.295 | 3.535 / 3.844 |
| 3 | 256 | cuda_ek_omp | 4 | 2.336 / 2.665 | 0.677 / 0.679 | 0.303 / 0.333 | 0.259 / 0.339 | 3.834 / 4.129 |
| 3 | 256 | cuda_ek_omp | 8 | 2.462 / 3.099 | 0.676 / 0.679 | 0.305 / 0.375 | 0.396 / 0.473 | 4.072 / 4.791 |
| 3 | 1024 | serial_ek | 1 | 17.302 / 17.973 | 326.381 / 352.749 | 0.000 / 0.000 | 2.207 / 2.478 | 345.950 / 374.096 |
| 3 | 1024 | openmp_ek | 1 | 17.055 / 17.962 | 320.167 / 340.424 | 0.000 / 0.000 | 2.114 / 2.282 | 339.239 / 359.749 |
| 3 | 1024 | openmp_ek | 2 | 8.751 / 9.232 | 164.494 / 175.301 | 0.000 / 0.000 | 1.044 / 1.142 | 174.563 / 184.824 |
| 3 | 1024 | openmp_ek | 4 | 8.539 / 9.090 | 133.132 / 143.270 | 0.000 / 0.000 | 0.992 / 1.237 | 142.925 / 152.693 |
| 3 | 1024 | openmp_ek | 8 | 8.743 / 9.801 | 132.496 / 137.204 | 0.000 / 0.000 | 1.115 / 1.396 | 142.736 / 147.836 |
| 3 | 1024 | cuda_ek | 1 | 17.231 / 18.130 | 2.275 / 2.285 | 1.013 / 1.082 | 1.963 / 2.273 | 23.231 / 24.418 |
| 3 | 1024 | cuda_ek_omp | 1 | 17.308 / 23.696 | 2.275 / 2.279 | 1.014 / 1.276 | 1.926 / 3.285 | 23.267 / 30.582 |
| 3 | 1024 | cuda_ek_omp | 2 | 8.679 / 9.023 | 2.274 / 2.283 | 0.979 / 1.048 | 0.967 / 2.184 | 13.689 / 14.718 |
| 3 | 1024 | cuda_ek_omp | 4 | 8.485 / 8.969 | 2.275 / 2.281 | 0.958 / 1.026 | 1.005 / 1.156 | 13.533 / 14.190 |
| 3 | 1024 | cuda_ek_omp | 8 | 8.694 / 9.520 | 2.275 / 2.282 | 1.019 / 1.117 | 1.171 / 1.474 | 13.981 / 14.865 |
| 3 | 4096 | serial_ek | 1 | 68.688 / 70.999 | 1279.520 / 1323.629 | 0.000 / 0.000 | 8.485 / 9.224 | 1356.526 / 1401.195 |
| 3 | 4096 | openmp_ek | 1 | 68.935 / 71.906 | 1286.663 / 1327.200 | 0.000 / 0.000 | 8.580 / 8.995 | 1363.639 / 1405.653 |
| 3 | 4096 | openmp_ek | 2 | 35.117 / 35.823 | 654.554 / 689.311 | 0.000 / 0.000 | 4.365 / 4.787 | 693.753 / 728.374 |
| 3 | 4096 | openmp_ek | 4 | 33.556 / 36.196 | 523.182 / 561.923 | 0.000 / 0.000 | 3.983 / 10.140 | 561.152 / 607.538 |
| 3 | 4096 | openmp_ek | 8 | 34.177 / 37.009 | 525.002 / 556.398 | 0.000 / 0.000 | 4.336 / 5.424 | 565.442 / 597.400 |
| 3 | 4096 | cuda_ek | 1 | 67.411 / 69.952 | 8.732 / 8.778 | 3.941 / 4.112 | 8.178 / 8.560 | 93.501 / 96.113 |
| 3 | 4096 | cuda_ek_omp | 1 | 68.050 / 70.246 | 8.733 / 8.778 | 4.004 / 4.121 | 8.282 / 8.795 | 94.397 / 97.390 |
| 3 | 4096 | cuda_ek_omp | 2 | 34.901 / 37.071 | 8.726 / 8.775 | 3.996 / 4.238 | 4.344 / 4.657 | 56.957 / 59.524 |
| 3 | 4096 | cuda_ek_omp | 4 | 33.843 / 35.357 | 8.737 / 8.784 | 4.044 / 4.140 | 4.140 / 4.458 | 56.100 / 57.871 |
| 3 | 4096 | cuda_ek_omp | 8 | 34.017 / 36.064 | 8.728 / 8.785 | 4.007 / 4.170 | 4.312 / 5.689 | 56.569 / 58.594 |
| 4 | 1 | serial_ek | 1 | 0.021 / 0.022 | 0.473 / 0.579 | 0.000 / 0.000 | 0.003 / 0.003 | 0.496 / 0.603 |
| 4 | 1 | openmp_ek | 1 | 0.023 / 0.026 | 0.504 / 0.565 | 0.000 / 0.000 | 0.004 / 0.004 | 0.532 / 0.592 |
| 4 | 1 | openmp_ek | 2 | 0.024 / 0.048 | 0.533 / 0.614 | 0.000 / 0.000 | 0.005 / 0.009 | 0.564 / 0.647 |
| 4 | 1 | openmp_ek | 4 | 0.030 / 0.043 | 0.598 / 0.658 | 0.000 / 0.000 | 0.006 / 0.006 | 0.636 / 0.697 |
| 4 | 1 | openmp_ek | 8 | 0.103 / 0.140 | 0.612 / 0.690 | 0.000 / 0.000 | 0.083 / 0.136 | 0.811 / 0.910 |
| 4 | 1 | cuda_ek | 1 | 0.021 / 0.024 | 0.177 / 0.180 | 0.025 / 0.030 | 0.003 / 0.003 | 0.234 / 0.262 |
| 4 | 1 | cuda_ek_omp | 1 | 0.022 / 0.025 | 0.177 / 0.178 | 0.025 / 0.026 | 0.004 / 0.004 | 0.238 / 0.244 |
| 4 | 1 | cuda_ek_omp | 2 | 0.029 / 0.042 | 0.178 / 0.180 | 0.027 / 0.028 | 0.006 / 0.006 | 0.249 / 0.262 |
| 4 | 1 | cuda_ek_omp | 4 | 0.031 / 0.046 | 0.178 / 0.179 | 0.027 / 0.039 | 0.006 / 0.007 | 0.253 / 0.279 |
| 4 | 1 | cuda_ek_omp | 8 | 0.097 / 0.141 | 0.182 / 0.188 | 0.033 / 0.046 | 0.087 / 0.119 | 0.424 / 0.464 |
| 4 | 16 | serial_ek | 1 | 0.355 / 0.540 | 7.912 / 8.467 | 0.000 / 0.000 | 0.038 / 0.063 | 8.327 / 9.052 |
| 4 | 16 | openmp_ek | 1 | 0.337 / 0.581 | 8.030 / 11.344 | 0.000 / 0.000 | 0.039 / 0.095 | 8.405 / 12.007 |
| 4 | 16 | openmp_ek | 2 | 0.176 / 0.241 | 4.069 / 4.391 | 0.000 / 0.000 | 0.022 / 0.036 | 4.278 / 4.648 |
| 4 | 16 | openmp_ek | 4 | 0.175 / 0.188 | 3.310 / 4.037 | 0.000 / 0.000 | 0.022 / 0.055 | 3.509 / 4.529 |
| 4 | 16 | openmp_ek | 8 | 0.223 / 0.314 | 3.328 / 3.905 | 0.000 / 0.000 | 0.074 / 0.141 | 3.619 / 4.299 |
| 4 | 16 | cuda_ek | 1 | 0.356 / 0.384 | 0.235 / 0.242 | 0.049 / 0.067 | 0.040 / 0.051 | 0.705 / 0.738 |
| 4 | 16 | cuda_ek_omp | 1 | 0.354 / 0.378 | 0.235 / 0.236 | 0.048 / 0.056 | 0.039 / 0.045 | 0.698 / 0.723 |
| 4 | 16 | cuda_ek_omp | 2 | 0.171 / 0.237 | 0.235 / 0.238 | 0.049 / 0.065 | 0.023 / 0.047 | 0.501 / 0.580 |
| 4 | 16 | cuda_ek_omp | 4 | 0.175 / 0.203 | 0.235 / 0.246 | 0.050 / 0.063 | 0.023 / 0.034 | 0.510 / 0.544 |
| 4 | 16 | cuda_ek_omp | 8 | 0.252 / 0.347 | 0.238 / 0.246 | 0.061 / 0.080 | 0.110 / 0.138 | 0.695 / 0.840 |
| 4 | 64 | serial_ek | 1 | 1.370 / 1.568 | 31.568 / 32.936 | 0.000 / 0.000 | 0.149 / 0.181 | 33.157 / 34.410 |
| 4 | 64 | openmp_ek | 1 | 1.353 / 1.493 | 31.631 / 35.039 | 0.000 / 0.000 | 0.152 / 0.178 | 33.165 / 36.655 |
| 4 | 64 | openmp_ek | 2 | 0.712 / 0.805 | 16.246 / 17.168 | 0.000 / 0.000 | 0.081 / 0.109 | 17.066 / 17.984 |
| 4 | 64 | openmp_ek | 4 | 0.662 / 0.791 | 12.975 / 13.423 | 0.000 / 0.000 | 0.081 / 0.122 | 13.749 / 14.207 |
| 4 | 64 | openmp_ek | 8 | 0.788 / 1.007 | 13.493 / 15.084 | 0.000 / 0.000 | 0.166 / 0.273 | 14.452 / 16.421 |
| 4 | 64 | cuda_ek | 1 | 1.378 / 1.575 | 0.338 / 0.340 | 0.116 / 0.142 | 0.154 / 0.186 | 2.044 / 2.262 |
| 4 | 64 | cuda_ek_omp | 1 | 1.385 / 1.657 | 0.338 / 0.339 | 0.115 / 0.148 | 0.156 / 0.231 | 2.061 / 2.378 |
| 4 | 64 | cuda_ek_omp | 2 | 0.707 / 0.765 | 0.338 / 0.342 | 0.117 / 0.142 | 0.082 / 0.134 | 1.326 / 1.408 |
| 4 | 64 | cuda_ek_omp | 4 | 0.684 / 0.743 | 0.339 / 0.344 | 0.115 / 0.130 | 0.081 / 0.115 | 1.303 / 1.365 |
| 4 | 64 | cuda_ek_omp | 8 | 0.837 / 1.078 | 0.339 / 0.365 | 0.131 / 0.153 | 0.205 / 0.248 | 1.611 / 1.843 |
| 4 | 256 | serial_ek | 1 | 5.538 / 5.981 | 126.944 / 129.217 | 0.000 / 0.000 | 0.620 / 0.738 | 133.116 / 135.524 |
| 4 | 256 | openmp_ek | 1 | 5.540 / 6.179 | 126.385 / 128.573 | 0.000 / 0.000 | 0.626 / 0.926 | 132.649 / 135.315 |
| 4 | 256 | openmp_ek | 2 | 2.810 / 3.273 | 64.168 / 66.863 | 0.000 / 0.000 | 0.324 / 0.411 | 67.486 / 70.114 |
| 4 | 256 | openmp_ek | 4 | 2.699 / 3.017 | 52.198 / 54.946 | 0.000 / 0.000 | 0.333 / 0.379 | 55.248 / 58.353 |
| 4 | 256 | openmp_ek | 8 | 2.855 / 3.964 | 52.666 / 65.924 | 0.000 / 0.000 | 0.417 / 0.632 | 56.167 / 70.623 |
| 4 | 256 | cuda_ek | 1 | 5.597 / 5.959 | 0.951 / 0.974 | 0.386 / 0.417 | 0.646 / 0.712 | 7.821 / 8.165 |
| 4 | 256 | cuda_ek_omp | 1 | 5.596 / 6.034 | 0.956 / 0.976 | 0.384 / 0.414 | 0.619 / 0.759 | 7.853 / 8.269 |
| 4 | 256 | cuda_ek_omp | 2 | 2.878 / 3.418 | 0.960 / 0.975 | 0.384 / 0.418 | 0.322 / 0.471 | 4.836 / 5.434 |
| 4 | 256 | cuda_ek_omp | 4 | 2.773 / 2.933 | 0.957 / 0.977 | 0.382 / 0.403 | 0.329 / 0.367 | 4.715 / 4.848 |
| 4 | 256 | cuda_ek_omp | 8 | 2.829 / 3.494 | 0.966 / 0.977 | 0.394 / 0.430 | 0.504 / 0.581 | 4.939 / 5.666 |
| 4 | 1024 | serial_ek | 1 | 22.655 / 24.395 | 513.669 / 530.830 | 0.000 / 0.000 | 2.632 / 2.856 | 539.059 / 556.656 |
| 4 | 1024 | openmp_ek | 1 | 22.323 / 25.382 | 519.333 / 583.269 | 0.000 / 0.000 | 2.781 / 3.286 | 544.546 / 612.378 |
| 4 | 1024 | openmp_ek | 2 | 11.676 / 13.054 | 268.903 / 280.292 | 0.000 / 0.000 | 1.406 / 1.665 | 282.324 / 298.651 |
| 4 | 1024 | openmp_ek | 4 | 11.128 / 11.696 | 211.085 / 225.468 | 0.000 / 0.000 | 1.337 / 1.542 | 223.453 / 238.342 |
| 4 | 1024 | openmp_ek | 8 | 11.253 / 12.703 | 210.513 / 215.817 | 0.000 / 0.000 | 1.447 / 1.794 | 223.307 / 228.353 |
| 4 | 1024 | cuda_ek | 1 | 22.646 / 23.410 | 3.267 / 3.273 | 1.396 / 1.512 | 2.576 / 2.946 | 31.029 / 32.191 |
| 4 | 1024 | cuda_ek_omp | 1 | 22.240 / 27.012 | 3.266 / 3.275 | 1.360 / 1.596 | 2.547 / 2.908 | 30.437 / 36.739 |
| 4 | 1024 | cuda_ek_omp | 2 | 11.305 / 12.429 | 3.266 / 3.275 | 1.319 / 1.371 | 1.299 / 1.676 | 18.171 / 20.007 |
| 4 | 1024 | cuda_ek_omp | 4 | 11.067 / 11.564 | 3.265 / 3.274 | 1.318 / 1.432 | 1.331 / 1.427 | 18.026 / 18.599 |
| 4 | 1024 | cuda_ek_omp | 8 | 11.214 / 12.414 | 3.264 / 3.274 | 1.383 / 1.455 | 1.482 / 1.849 | 18.394 / 20.556 |
| 4 | 4096 | serial_ek | 1 | 89.935 / 93.572 | 2047.727 / 2094.384 | 0.000 / 0.000 | 10.942 / 11.822 | 2147.967 / 2200.216 |
| 4 | 4096 | openmp_ek | 1 | 89.916 / 92.748 | 2059.277 / 2114.378 | 0.000 / 0.000 | 10.805 / 12.219 | 2161.295 / 2217.698 |
| 4 | 4096 | openmp_ek | 2 | 46.701 / 48.898 | 1068.518 / 1139.080 | 0.000 / 0.000 | 5.792 / 6.175 | 1120.594 / 1191.072 |
| 4 | 4096 | openmp_ek | 4 | 46.105 / 57.523 | 869.639 / 971.885 | 0.000 / 0.000 | 5.592 / 8.591 | 919.722 / 1031.991 |
| 4 | 4096 | openmp_ek | 8 | 45.978 / 50.460 | 878.751 / 924.261 | 0.000 / 0.000 | 5.975 / 6.931 | 930.389 / 976.505 |
| 4 | 4096 | cuda_ek | 1 | 95.988 / 100.764 | 12.659 / 12.703 | 5.573 / 5.861 | 11.692 / 14.481 | 133.992 / 138.131 |
| 4 | 4096 | cuda_ek_omp | 1 | 90.447 / 92.973 | 12.658 / 12.694 | 5.451 / 5.694 | 11.070 / 11.588 | 127.329 / 130.117 |
| 4 | 4096 | cuda_ek_omp | 2 | 46.491 / 49.642 | 12.659 / 12.706 | 5.476 / 5.722 | 5.631 / 6.268 | 77.782 / 81.963 |
| 4 | 4096 | cuda_ek_omp | 4 | 45.297 / 52.449 | 12.653 / 12.685 | 5.445 / 6.185 | 5.493 / 9.528 | 76.828 / 93.182 |
| 4 | 4096 | cuda_ek_omp | 8 | 45.075 / 51.644 | 12.631 / 12.689 | 5.380 / 5.652 | 5.762 / 7.492 | 76.234 / 84.800 |

#### ML-KEM `ek` Speedup at 4096 Keys (best thread count per method, relative to `serial_ek`)

| k | `serial_ek` (ms) | `openmp_ek` best (ms, th, speedup) | `cuda_ek` (ms, speedup) | `cuda_ek_omp` best (ms, th, speedup) |
|---:|---:|---:|---:|---:|
| 2 | 778.364 | 326.717 (8 th, 2.38x) | 96.341 (8.08x) | 52.308 (4 th, 14.88x) |
| 3 | 1356.526 | 561.152 (4 th, 2.42x) | 93.501 (14.51x) | 56.100 (4 th, 24.18x) |
| 4 | 2147.967 | 919.722 (4 th, 2.34x) | 133.992 (16.03x) | 76.234 (8 th, 28.18x) |

---

## 10. UI Screenshots

Figures 19–31 show the seven pages of `ui/index.html` captured in headless Chromium at `1440px` width in light mode (`0` console errors, `0` page errors; tall pages split into readable sections).

![Figure 19](report_assets/screenshots/01_overview_part1.png)
**Figure 19.** UI Overview page (`#dashboard`, part 1).

![Figure 20](report_assets/screenshots/01_overview_part2.png)
**Figure 20.** UI Overview page (`#dashboard`, part 2).

![Figure 21](report_assets/screenshots/01_overview_part3.png)
**Figure 21.** UI Overview page (`#dashboard`, part 3).

![Figure 22](report_assets/screenshots/02_benchmarks_part1.png)
**Figure 22.** UI Benchmarks page (`#results`, part 1).

![Figure 23](report_assets/screenshots/02_benchmarks_part2.png)
**Figure 23.** UI Benchmarks page (`#results`, part 2).

![Figure 24](report_assets/screenshots/02_benchmarks_part3.png)
**Figure 24.** UI Benchmarks page (`#results`, part 3).

![Figure 25](report_assets/screenshots/03_execution.png)
**Figure 25.** UI Execution walkthrough page (`#simulation`).

![Figure 26](report_assets/screenshots/04_ntt_lab.png)
**Figure 26.** UI NTT Lab page (`#nttlab`).

![Figure 27](report_assets/screenshots/05_optimisation_study_part1.png)
**Figure 27.** UI Optimisation study page (`#study`, part 1).

![Figure 28](report_assets/screenshots/05_optimisation_study_part2.png)
**Figure 28.** UI Optimisation study page (`#study`, part 2).

![Figure 29](report_assets/screenshots/05_optimisation_study_part3.png)
**Figure 29.** UI Optimisation study page (`#study`, part 3).

![Figure 30](report_assets/screenshots/06_mlkem_ek.png)
**Figure 30.** UI ML-KEM `ek` page (`#mlkem_ek`).

![Figure 31](report_assets/screenshots/07_quantum_safe_server.png)
**Figure 31.** UI Quantum-safe server simulation page (`#server`, captured after Server B completed a 4096-key batch).
