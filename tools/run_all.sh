#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
RESULTS_DIR=${QS_RESULTS_DIR:-"$ROOT/results"}
BUILD_DIR="$RESULTS_DIR/build"
mkdir -p "$RESULTS_DIR"

cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DQS_ENABLE_CUDA=ON -DQS_ENABLE_MPI=ON -DQS_ENABLE_OPENMP=ON \
    -DBUILD_TESTING=ON
cmake --build "$BUILD_DIR" --parallel
ctest --test-dir "$BUILD_DIR" --output-on-failure

"$BUILD_DIR/qs_matvec_benchmark" --output "$RESULTS_DIR/matvec-all-ranks1.csv"
if command -v mpirun >/dev/null 2>&1; then
    mpirun -n 2 "$BUILD_DIR/qs_matvec_benchmark" --output "$RESULTS_DIR/matvec-all-ranks2.csv"
fi

OPENACC_CC=${OPENACC_CC:-gcc-13}
if command -v "$OPENACC_CC" >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    CC="$OPENACC_CC" QS_OPENACC_CSV="$RESULTS_DIR/matvec-openacc.csv" \
        QS_OPENACC_BUILD_DIR="$BUILD_DIR/openacc" "$ROOT/tools/run_openacc.sh"
else
    printf '%s\n' "Skipping OpenACC: GCC NVPTX offload compiler or visible NVIDIA GPU is unavailable."
fi
