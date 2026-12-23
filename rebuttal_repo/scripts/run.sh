#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
 build)
    g++ -O3 -ffp-contract=off -shared -fPIC scripts/score.cpp -o scripts/score.so
    ;;
 pilot)
    python3 -u scripts/p0.py -1 >results/pilot.log 2>&1
    python3 tests/native_check.py >tests/native.log
    ;;
 batch)
    test -s results/pilot.json
    test -s scripts/score.so
    mkdir -p results/paired
    count=$(python3 -c "import json;print(json.load(open('configs/p0.json'))['replicates'])")
    seq 0 "$((count-1))" | xargs -P "${JOBS:-5}" -n 1 bash -c '
        key=$(printf "g%02d" "$1")
        test -s results/paired/$key.json || python3 -u scripts/p0.py "$1" --native >results/paired/$key.log 2>&1' _
    ;;
 summary)
    python3 scripts/summarize.py | tee tests/summary.log
    python3 scripts/report.py
    ;;
 *) echo 'Use build, pilot, batch or summary' >&2; exit 2 ;;
esac
