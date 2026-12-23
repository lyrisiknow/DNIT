"""Recompute directed edge errors from continuous predictions."""
import csv
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
tables = root / 'tables'
with (tables/'rebuttal_q4_long.csv').open() as f:
    ref = {int(r['graph']): r for r in csv.DictReader(f) if r['method']=='ComInf'}
rows=[]
for i in range(10):
    name=f'medium_{i:02}_0'
    with np.load(root/'section3/runs'/name/'inputs.npz') as data:
        p=data['prob'].astype(float)
    with np.load(root/'e1/runs'/name/'ComInf.npz') as data:
        a=data['A'].astype(float)
    assert p.shape==a.shape==(1000,1000)
    mask=(p>0)&~np.eye(len(p),dtype=bool)
    err=(a-p)[mask]
    scores=[np.abs(err).mean(),np.sqrt(np.mean(err**2))]
    np.testing.assert_allclose(scores,[float(ref[i][k]) for k in ('edge_mae','edge_rmse')],atol=1e-7,rtol=0)
    rows.append([i,'ComInf',mask.sum(),*scores])
means=np.mean([r[-2:] for r in rows],axis=0)
print(means)
with (tables/'R3_1218_edges.csv').open('w') as f:
    out=csv.writer(f)
    out.writerow(['graph','method','directed_edges','mae','rmse'])
    out.writerows(rows)
    out.writerow(['mean','ComInf','',*means])
