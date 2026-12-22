#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

BUILD_DIR="$ROOT/build-study"
OUT_DIR="$ROOT/new_results"
mkdir -p "$OUT_DIR"

cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DQS_ENABLE_CUDA=ON \
    -DQS_ENABLE_STAGE1=ON \
    -DQS_ENABLE_STAGE2=ON \
    -DQS_ENABLE_STAGE3=ON \
    -DQS_ENABLE_STAGE4=ON \
    -DBUILD_TESTING=ON

cmake --build "$BUILD_DIR" --parallel

echo "[run_study] Running CTest correctness suite first..."
ctest --test-dir "$BUILD_DIR" --output-on-failure

echo "[run_study] Running quick benchmark smoke test..."
"$BUILD_DIR/qs_study_benchmark" --quick --output "$OUT_DIR/study-quick.csv"

echo "[run_study] Running Stage 1 (mapping x reduction) benchmark..."
"$BUILD_DIR/qs_study_benchmark" --stage 1 --output "$OUT_DIR/study-stage1.csv"

echo "[run_study] Running Stage 3 (FIPS 203 matrix generation + NTT domain) benchmark..."
"$BUILD_DIR/qs_study_benchmark" --stage 3 --output "$OUT_DIR/study-stage3.csv"

echo "[run_study] Done. Results saved in $OUT_DIR"
