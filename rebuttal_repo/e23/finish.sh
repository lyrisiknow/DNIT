set -eu
cd "$(dirname "$0")/.."
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bu e23/measure.py a >e23/logs/a_refresh 2>&1
python -Bu e23/stats23.py
python -Bu e23/verify.py
python -Bu e23/plot.py
