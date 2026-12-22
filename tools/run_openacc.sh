#!/usr/bin/env bash
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
CC=${CC:-gcc}
BUILD_DIR=${QS_OPENACC_BUILD_DIR:-/tmp/quantumshield-openacc}
CSV_PATH=${QS_OPENACC_CSV:-matvec_openacc_observations.csv}
mkdir -p "$BUILD_DIR"
REVISION=$(git rev-parse --short HEAD 2>/dev/null || printf unknown)
BUILD_FLAGS='-O3 -DNDEBUG -DQS_HAVE_OPENACC -Iinclude -fopenacc -foffload=nvptx-none -foffload-options=nvptx-none=-misa=sm_35 -foffload-options=nvptx-none=-Wa,--no-verify -fcf-protection=none -fno-stack-protector'
META_FLAGS=(
    -DQS_SOURCE_REVISION=\"$REVISION\"
    -DQS_SOURCE_DIRTY=\"unknown\"
    -DQS_BUILD_TYPE=\"Release\"
    -DQS_COMPILER=\"GCC-13\"
    "-DQS_BUILD_FLAGS=\"$BUILD_FLAGS\""
)

FLAGS=(
    -O3 -DNDEBUG -DQS_HAVE_OPENACC -Iinclude
    -fopenacc -foffload=nvptx-none
    -foffload-options=nvptx-none=-misa=sm_35
    -foffload-options=nvptx-none=-Wa,--no-verify
    -fcf-protection=none -fno-stack-protector
)
SOURCES=(
    src/math/qs_math.c
    src/math/qs_poly.c
    src/math/qs_matvec.c
    src/ntt/qs_ntt.c
    src/math/qs_matvec_openacc.c
)

printf '%s\n' '[run_openacc] Building OpenACC correctness test.'
"$CC" "${FLAGS[@]}" "${SOURCES[@]}" tests/test_matvec_openacc.c \
    -o "$BUILD_DIR/test_matvec_openacc"
printf '%s\n' '[run_openacc] Running OpenACC correctness test.'
"$BUILD_DIR/test_matvec_openacc"

printf '%s\n' '[run_openacc] Building OpenACC benchmark.'
"$CC" "${FLAGS[@]}" "${META_FLAGS[@]}" "${SOURCES[@]}" benchmarks/matvec_benchmark.c \
    -o "$BUILD_DIR/qs_matvec_benchmark"
printf '%s\n' '[run_openacc] Running OpenACC benchmark.'
"$BUILD_DIR/qs_matvec_benchmark" --output "$CSV_PATH"
