#!/usr/bin/env bash
# Checks that every version finds exactly the same objects.
# Usage: tests/compare_versions.sh BUILD_DIR   (extra options go to each program)
set -euo pipefail

build=$1
shift
if [[ ! -d data/frames || ! -f models/mobilenet_iter_73000.caffemodel ]]; then
    echo "skipped: run scripts/prepare_data.py first"
    exit 77
fi

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

"$build/detect_sequential" --csv "$out/sequential.csv" "$@" > /dev/null
[[ $(wc -l < "$out/sequential.csv") -gt 1 ]] || { echo "FAIL: baseline found nothing"; exit 1; }

status=0
check() {
    local name=$1
    shift
    "$@" --csv "$out/$name.csv" > /dev/null
    if cmp -s "$out/sequential.csv" "$out/$name.csv"; then
        echo "ok    $name"
    else
        echo "FAIL  $name differs from sequential"
        diff "$out/sequential.csv" "$out/$name.csv" | head -5 || true
        status=1
    fi
}

check openmp-1 "$build/detect_openmp" --threads 1 "$@"
check openmp-4 "$build/detect_openmp" --threads 4 "$@"
check hybrid-2x2 mpirun --bind-to none -np 2 "$build/detect_hybrid" --threads 2 "$@"
check hybrid-3x1 mpirun --bind-to none -np 3 "$build/detect_hybrid" --threads 1 "$@"
exit $status
