#!/bin/bash
set -eu
cd "$(dirname "$0")"
python -Bu score.py 3 >logs/score_update 2>&1
python -Bu stats.py
python -Bu verify.py >logs/verify 2>&1
cat logs/verify
python -S audit_coverage.py
