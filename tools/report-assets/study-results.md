## Optimisation study (CUDA mappings, reductions, and GPU matrix generation)

Measured on Tesla T4 (CC 7.5) with Intel(R) Xeon(R) CPU @ 2.00GHz (4 logical cores), GNU-13.3.0, revision `e5e8862` (5 warm-ups, 30 repeats; median ms).

### Important caveats

- `per_key` computes $k^2 + k$ forward NTTs per key (each secret polynomial once per column), whereas `per_poly`, `per_butterfly_smem`, and `baseline` compute $2k^2$ forward NTTs.
- In `matvec_std` at `k=4`, 4096 keys, `per_butterfly_smem` (`barrett`) has `generation + transfer + compute` = 77.43 + 18.67 + 28.89 = 124.99 ms vs `end_to_end` = 155.98 ms (a 30.99 ms gap). Host-side packing and unpacking in `qs_cuda_matvec_mapping` is the likely, unmeasured, cause of this gap.
- Why `per_poly` compute slows down (`182.34` ms at `k=3`, `332.25` ms at `k=4`, 4096 keys, `mod_q`) compared to `per_key` (`34.83` ms and `64.24` ms) is inferred from its 512-byte-strided global-memory accesses and $2k^2$ forward NTTs, not profiled with hardware counters.
- Montgomery reduction is not faster in every case (for example, in `matvec_std` `per_butterfly_smem` at `k=2`, 4096 keys, `mod_q` compute is `4.514` ms vs `montgomery` `6.269` ms; in `per_poly` at `k=3`, 4096 keys, `barrett` compute is `175.048` ms vs `montgomery` `179.467` ms).
- Study `end_to_end` in `matvec_std` includes host input generation (`qs_matvec_generate`), so do not compare it with `final_results/`. The two study workloads (`matvec_std` and `ntt_domain_gen`) are not comparable either.

### Stage 1 & 2: `matvec_std` at 4096 keys (compute vs end-to-end, median ms)

| Mapping | Reduction | k=2 compute | k=2 end_to_end | k=3 compute | k=3 end_to_end | k=4 compute | k=4 end_to_end |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | mod_q | 23.623 | 66.390 | 34.749 | 114.327 | 68.939 | 193.557 |
| per_key | mod_q | 17.820 | 57.569 | 34.830 | 97.828 | 64.245 | 155.462 |
| per_key | barrett | 13.079 | 53.415 | 28.979 | 91.855 | 53.278 | 145.084 |
| per_key | montgomery | 10.297 | 50.478 | 23.049 | 84.536 | 40.164 | 131.909 |
| per_poly | mod_q | 29.995 | 72.957 | 182.338 | 261.849 | 332.250 | 459.357 |
| per_poly | barrett | 27.875 | 70.582 | 175.048 | 255.272 | 345.220 | 473.178 |
| per_poly | montgomery | 28.601 | 71.918 | 179.467 | 258.820 | 327.365 | 452.463 |
| per_butterfly_smem | mod_q | 4.514 | 46.790 | 10.159 | 89.967 | 34.323 | 159.590 |
| per_butterfly_smem | barrett | 6.402 | 48.760 | 16.411 | 95.073 | 28.895 | 155.978 |
| per_butterfly_smem | montgomery | 6.269 | 48.923 | 13.944 | 92.544 | 24.574 | 149.658 |

### Stage 3: `ntt_domain_gen` at 4096 keys (generation, compute, end-to-end, median ms)

| Mapping | Reduction | k=2 gen | k=2 compute | k=2 e2e | k=3 gen | k=3 compute | k=3 e2e | k=4 gen | k=4 compute | k=4 e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| per_key | mod_q | 0.313 | 6.379 | 13.145 | 0.971 | 10.893 | 21.560 | 1.448 | 16.257 | 30.037 |
| per_key | barrett | 0.312 | 4.620 | 11.650 | 0.972 | 8.074 | 18.245 | 1.454 | 12.414 | 26.245 |
| per_key | montgomery | 0.313 | 4.047 | 10.824 | 0.972 | 7.118 | 17.470 | 1.441 | 10.836 | 24.497 |
| per_poly | mod_q | 0.327 | 5.383 | 12.203 | 0.952 | 11.909 | 22.615 | 1.547 | 26.193 | 40.773 |
| per_poly | barrett | 0.321 | 5.163 | 11.869 | 0.954 | 11.669 | 22.039 | 1.559 | 25.090 | 39.610 |
| per_poly | montgomery | 0.320 | 5.142 | 11.832 | 0.951 | 11.385 | 21.934 | 1.522 | 25.774 | 40.139 |
| per_butterfly_smem | mod_q | 0.316 | 1.639 | 8.196 | 0.969 | 2.596 | 12.957 | 1.420 | 3.670 | 17.234 |
| per_butterfly_smem | barrett | 0.311 | 1.017 | 7.238 | 0.979 | 1.606 | 11.631 | 1.430 | 2.265 | 15.741 |
| per_butterfly_smem | montgomery | 0.313 | 0.895 | 7.289 | 0.977 | 1.417 | 11.639 | 1.438 | 2.003 | 15.616 |
