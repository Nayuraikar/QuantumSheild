# Experimental methodology

## Correctness first

Use the C11 implementation as an independent reference for shared arithmetic. Add unit tests at each layer and official vectors for complete standardized operations when those operations exist. Cross-check complete KEM outputs against a trusted implementation used strictly as a verifier/baseline. Record vector source/version and test inputs. Test malformed ciphertext handling and implicit rejection when decapsulation is implemented. Do not alter FIPS 203 behavior to improve timings.

## Performance measurements

Compare sequential CPU, multicore CPU, basic CUDA, shared-memory CUDA, fused CUDA, AWACS-selected CUDA, and hybrid execution as each becomes available. Report kernel-only time separately from transfer-inclusive and end-to-end latency. Use CUDA events for GPU intervals; use an appropriate monotonic host clock for CPU and end-to-end intervals. Include warm-up count, trial count, aggregation (at least median and spread), batch sizes, parameter set, compiler flags, and all relevant hardware/software details.

Measure throughput, speedup against a named baseline, transfer overhead, batch-size scaling, and (when tooling exposes them) occupancy, register count, and shared-memory use. Avoid comparing runs with different input work or correctness behavior. Preserve raw measurements and scripts; never create synthetic results or fill missing measurements with estimates.

The initial CUDA benchmark executable checks its NTT and polynomial multiplication outputs against the CPU implementation before printing timing values. It reports CUDA-event H2D, kernel-sequence, and D2H intervals separately, plus host-clock end-to-end time; CPU timings use a monotonic host clock. Its first run is a single sample without warm-up or statistical summaries, so it is only benchmark scaffolding. Use repeated warm-ups/trials and record the device/runtime/compiler details before interpreting measurements.

## Reproducibility

Record OS, CPU, GPU model and memory, CUDA toolkit/runtime, compiler and version, CMake options, source revision, configuration, input sizes, repetitions, and warm-up policy. Kaggle hardware can vary between sessions, so detect it at runtime and attach the detected metadata to each run. The current repository has no performance results and no benchmark implementation yet.
