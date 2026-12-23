#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tables logs runs
g++ -O3 -mpopcnt -shared -fPIC greedy.cpp -o greedy.so
python -Bu data.py >logs/data 2>&1
python -Bu train.py 12 >logs/train 2>&1
python -Bu baselines.py 5 >logs/base2 2>&1
python -Bu variants.py 5 >logs/variants 2>&1
python -Bu longrun.py >logs/long 2>&1
python -Bu empirical.py >logs/empirical2 2>&1
python -Bu empirical_variants.py >logs/emp_var 2>&1
python -Bu check_baselines.py >logs/check 2>&1
bash refresh.sh
