#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 9>runs/scale_batch.lock
flock -n 9 || exit 0
for n in 1000 5000 10000; do
    echo "Starting $n (50/100)"
    python -Bu scale.py "$n" >>"logs/scale_50_100_$n" 2>&1
    python -S - <<'PY'
import csv,json,pathlib
rows=[]
for n in (1000,5000,10000):
    f=pathlib.Path(f'runs/scale_50_100/{n}/result.json')
    if not f.exists():continue
    row=json.loads(f.read_text())
    assert (row['n'],row['cascades'],row['threads'],row['steps1'],row['steps2'])==(n,n,8,50,100)
    rows.append(row)
dest=pathlib.Path('../tables/R3_scale_50_100.csv')
with dest.with_suffix('.tmp').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
dest.with_suffix('.tmp').replace(dest)
print('Verified',rows[-1]['n'],rows[-1]['total'],rows[-1]['roc'])
PY
done
