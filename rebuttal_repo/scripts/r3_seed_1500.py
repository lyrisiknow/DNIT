"""Recompute seed hits for the stored 1,500-cascade two-stage runs."""
import csv, hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=[]
with (root/'tables/E1_medium.csv').open() as f:
    for row in csv.DictReader(f):
        if row['method']!='ComInf' or row['ratio']!='2':
            continue
        source=root/row['src']/'inputs.npz'
        assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
        with np.load(source) as data, np.load(root/row['dest']/'stage1.npz') as fit:
            x,y,rho=data['S'],data['seeds'],fit['rho']
            assert str(fit['sha256'].item())==row['sha256']
        assert x.shape==rho.shape==(1500,1000) and np.isfinite(rho).all()
        assert x[np.arange(len(y)),y].all()
        order=np.argsort(-np.where(x>0,rho,-np.inf),axis=1,kind='stable')[:,:5]
        hits=[int((order[:,:k]==y[:,None]).any(1).sum()) for k in (1,5)]
        assert hits[0]==(rho.argmax(1)==y).sum()
        rows.append([row['graph'],len(y),*hits,float(row['ap_long'])])
assert len(rows)==len({r[0] for r in rows})==10
with (root/'tables/R3_seed_1500.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['graph','cascades','hits1','hits5','posterior_pr_auc'])
    w.writerows(rows)
a=np.array(rows,dtype=float)
print(a[:,2:4].sum(0),a[:,2:4].sum(0)/a[:,1].sum(),a[:,4].mean())
