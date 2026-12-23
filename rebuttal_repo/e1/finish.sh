set -eu
cd "$(dirname "$0")/.."
python -Bu e1/score.py remaining
python -Bu e1/report.py
python -Bu e23/long_ablation.py
