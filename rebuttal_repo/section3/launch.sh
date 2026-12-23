set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
seq 0 39 | xargs -P "$2" -n1 bash -c 'python3 -u "$0.py" "$1" "$2" > "logs/${0}_${1}_$2.log" 2>&1' "$3" "$1"
