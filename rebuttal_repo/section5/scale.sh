cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_NUM_THREADS=8
: >logs/exit.log
for n in 3000 4000 1000; do
  python -Bu scale.py "$n" > "logs/$n.log" 2>&1
  echo "$n $?" >>logs/exit.log
done
