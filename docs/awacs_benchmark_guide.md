# AWACS benchmark guide

Run these commands from the repository root on a CUDA-enabled Kaggle notebook with the repository and CUDA toolkit available.

## Build and correctness gate

```sh
cmake -S . -B build-cuda -DQS_ENABLE_CUDA=ON -DBUILD_TESTING=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
./build-cuda/test_cuda
```

Proceed only when CUDA compilation succeeds and the tests report success on the attached GPU. Record `nvidia-smi`, `nvcc --version`, and the Git revision alongside the generated run.

## Small smoke sweep

The executable currently has the complete fixed workload matrix. Use reduced repetitions first to verify completion and output schema:

```sh
./build-cuda/qs_cuda_benchmark --warmup 1 --iterations 2
python3 -c 'import csv,glob; p=glob.glob("results/awacs-*/observations.csv")[-1]; rows=list(csv.DictReader(open(p))); assert rows and all(r["valid"]=="1" for r in rows); print(p, len(rows), sorted({r["metric"] for r in rows}))'
```

## Full benchmark

```sh
./build-cuda/qs_cuda_benchmark --warmup 20 --iterations 100
python3 -c 'import csv,glob; p=glob.glob("results/awacs-*/observations.csv")[-1]; rows=list(csv.DictReader(open(p))); assert rows and all(r["valid"]=="1" for r in rows); print(p, len(rows), sorted({r["operation"] for r in rows}), sorted({r["metric"] for r in rows}))'
```

Each invocation creates a new timestamped run directory and fails if that exact directory already exists. Do not move or edit the raw CSV before archiving it. Group by operation, policy, configuration ID, batch size and metric to calculate statistics. Compare kernel sequence only to kernel sequence, and API end-to-end only to API end-to-end. For batch throughput, use batch size divided by each observation's latency in seconds. The `fixed-explicit-same-config-default` rows duplicate the default chunk as an explicit configuration, while `rule-policy-overhead-same-config` rows are distinct policy invocations with the same selected chunk; they allow policy/API overhead comparisons and do not represent different kernel configurations.

The benchmark records raw observations and prints summaries. For final claims, retain GPU model/device, compute capability, runtime/driver, compiler and revision from the CSV and Kaggle logs. Do not treat an experimental best-chunk oracle as an independently validated selector.
