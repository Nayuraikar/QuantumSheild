#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "QuantumShield Kaggle environment"
python3 tools/environment_check.py
command -v cmake >/dev/null || { echo "CMake is required." >&2; exit 1; }
command -v nvcc >/dev/null || { echo "NVCC is unavailable; install/select a Kaggle GPU accelerator and CUDA image." >&2; exit 1; }

cmake -S . -B build -DQS_ENABLE_CUDA=ON -DBUILD_TESTING=ON
cmake --build build --parallel
echo "CPU arithmetic tests: ctest --test-dir build --output-on-failure"
echo "CUDA device smoke test: ./build/qs_cuda_smoke"
