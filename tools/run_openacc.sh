#!/usr/bin/env bash
set -eu

CC=${CC:-gcc}
BUILD_DIR=${QS_OPENACC_BUILD_DIR:-/tmp/quantumshield-openacc}
CSV_PATH=${QS_OPENACC_CSV:-matvec_openacc_observations.csv}
mkdir -p "$BUILD_DIR"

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

"$CC" "${FLAGS[@]}" "${SOURCES[@]}" tests/test_matvec_openacc.c \
    -o "$BUILD_DIR/test_matvec_openacc"
"$BUILD_DIR/test_matvec_openacc"

"$CC" "${FLAGS[@]}" "${SOURCES[@]}" benchmarks/matvec_benchmark.c \
    -o "$BUILD_DIR/qs_matvec_benchmark"
"$BUILD_DIR/qs_matvec_benchmark" --output "$CSV_PATH"
