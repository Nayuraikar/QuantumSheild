#!/usr/bin/env bash
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
RESULTS_DIR=${QS_RESULTS_DIR:-"$ROOT/results"}
BUILD_DIR="$RESULTS_DIR/build"
mkdir -p "$RESULTS_DIR"
FAILURES=0

run_stage() {
    local label=$1
    shift
    printf '\n[run_all] Running stage: %s\n' "$label"
    if "$@"; then
        printf '[run_all] Stage passed: %s\n' "$label"
        return 0
    fi
    printf '[run_all] Stage failed: %s\n' "$label" >&2
    FAILURES=1
    return 1
}

run_csv_stage() {
    local label=$1 temporary_csv=$2 final_csv=$3
    shift 3
    printf '\n[run_all] Running stage: %s\n' "$label"
    if "$@" && mv -f "$temporary_csv" "$final_csv"; then
        printf '[run_all] Stage passed: %s (saved %s)\n' "$label" "$final_csv"
        return 0
    fi
    printf '[run_all] Stage failed: %s; previous CSV, if any, was preserved\n' "$label" >&2
    FAILURES=1
    return 1
}

BUILD_READY=0
if run_stage "CMake configure" cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DQS_ENABLE_CUDA=ON -DQS_ENABLE_MPI=ON -DQS_ENABLE_OPENMP=ON \
    -DBUILD_TESTING=ON; then
    if run_stage "build available targets" cmake --build "$BUILD_DIR" --parallel; then
        BUILD_READY=1
    fi
fi

if (( BUILD_READY )); then
    run_stage "CTest suite" ctest --test-dir "$BUILD_DIR" --output-on-failure || true

    csv_tmp="$RESULTS_DIR/.matvec-all-ranks1.$$.csv"
    run_csv_stage "single-rank matvec benchmark" "$csv_tmp" \
        "$RESULTS_DIR/matvec-all-ranks1.csv" \
        "$BUILD_DIR/qs_matvec_benchmark" --output "$csv_tmp" || true

    csv_tmp="$RESULTS_DIR/.mlkem-ek.$$.csv"
    run_csv_stage "ML-KEM ek generation benchmark" "$csv_tmp" \
        "$RESULTS_DIR/mlkem-ek.csv" \
        "$BUILD_DIR/qs_mlkem_ek_benchmark" --output "$csv_tmp" || true

    if command -v mpirun >/dev/null 2>&1; then
        csv_tmp="$RESULTS_DIR/.matvec-all-ranks2.$$.csv"
        run_csv_stage "two-rank matvec benchmark" "$csv_tmp" \
            "$RESULTS_DIR/matvec-all-ranks2.csv" \
            mpirun -n 2 "$BUILD_DIR/qs_matvec_benchmark" --output "$csv_tmp" || true
    else
        printf '\n[run_all] Skipping stage: two-rank benchmark (mpirun unavailable)\n'
    fi
else
    printf '\n[run_all] Skipping CTest and CMake benchmarks because build is unavailable.\n' >&2
fi

OPENACC_CC=${OPENACC_CC:-gcc-13}
if command -v "$OPENACC_CC" >/dev/null 2>&1 &&
   command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    csv_tmp="$RESULTS_DIR/.matvec-openacc.$$.csv"
    run_csv_stage "OpenACC test and benchmark" "$csv_tmp" \
        "$RESULTS_DIR/matvec-openacc.csv" \
        env CC="$OPENACC_CC" QS_OPENACC_CSV="$csv_tmp" \
            QS_OPENACC_BUILD_DIR="$BUILD_DIR/openacc" "$ROOT/tools/run_openacc.sh" || true
else
    printf '\n[run_all] Skipping stage: OpenACC (GCC NVPTX compiler or NVIDIA GPU unavailable).\n'
fi

if (( FAILURES )); then
    printf '\n[run_all] Completed with failed stages; successful CSVs are preserved in %s\n' "$RESULTS_DIR" >&2
    exit 1
fi
printf '\n[run_all] All available stages completed; CSVs are in %s\n' "$RESULTS_DIR"
