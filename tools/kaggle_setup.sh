#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "QuantumShield Kaggle environment"
sh tools/environment_check.sh
command -v cmake >/dev/null || { echo "CMake is required." >&2; exit 1; }
command -v nvcc >/dev/null || { echo "NVCC is unavailable; install/select a Kaggle GPU accelerator and CUDA image." >&2; exit 1; }

cmake -S . -B build -DQS_ENABLE_CUDA=ON -DQS_ENABLE_MPI=ON -DBUILD_TESTING=ON
cmake --build build --parallel
echo "Correctness tests: ctest --test-dir build --output-on-failure"
echo "MPI benchmark example: mpirun -n 4 ./build/qs_matvec_benchmark --output results/matvec-r4.csv"
