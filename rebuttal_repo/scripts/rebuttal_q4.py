"""Summarize stored Medium 2:1 long runs. Run from any directory."""
import csv, hashlib
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
rows = []
for row in csv.DictReader((root/'tables/E1_medium.csv').open()):
    if row['ratio'] != '2':
        continue
    src = root/row['src']/'inputs.npz'
    dest = root/row['dest']
    assert hashlib.sha256(src.read_bytes()).hexdigest() == row['sha256']
    with np.load(src) as data:
        c,p,x,y = (data[k] for k in ['C','prob','S','seeds'])
    with np.load(dest/'stage1.npz') as stage:
        rho = stage['rho']
    with np.load(dest/(row['method']+'.npz')) as model:
        a = model['A']
    assert np.isfinite(a).all() and np.isfinite(rho).all() and np.all(x[np.arange(len(y)),y])
    k = x.sum(1)
    hit = rho.argmax(1)==y
    out = dict(graph=row['graph'],method=row['method'],acc=hit.mean(),multi_acc=hit[k>1].mean(),random_expected=(1/k).mean())
    valid = ~np.eye(len(c),dtype=bool)
    same = c[:,None]==c[None,:]
    pred = (a>=np.where(same,float(row['inner_long']),float(row['outer_long']))) & valid
    true = (p>0)&valid
    assert np.triu((pred|pred.T)&true,1).sum()==int(row['tp_long'])
    for name,mask in [('edge',true),('all',valid)]:
        err = (a[mask]-p[mask]).astype(float)
        out[name+'_mae']=np.abs(err).mean()
        out[name+'_rmse']=np.sqrt(np.mean(err**2))
    for name,mask in [('in',same),('out',~same)]:
        tp=(true&pred&mask).sum()
        out[name+'_recall']=tp/(true&mask).sum()
        out[name+'_f1']=2*tp/((true&mask).sum()+(pred&mask).sum())
    rows.append(out)
for method in ['ComInf','NoReg']:
    subset=[r for r in rows if r['method']==method]
    assert len(set(r['graph'] for r in subset))==len(subset)==10
    print(method,{key:round(float(np.mean([r[key] for r in subset])),7) for key in list(rows[0])[2:]})
with (root/'tables/rebuttal_q4_long.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
