"""Quantify the effect of seed replacement and diagnose low-resolution ablations."""
import csv,json
import numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
rows=[]
def adjusted(s,rho):
    normal=1-rho
    freq=(normal*s).sum(0)/(normal.sum(0)+1e-8)
    inv=1/(freq+1e-8)
    return np.clip(inv/inv.mean(),.1,10)
for folder in sorted((base/'runs').glob('*_*_*')):
    if not (folder/'metrics.json').exists(): continue
    row=json.loads((folder/'metrics.json').read_text())['spread']
    with np.load(folder/'inputs.npz') as f:
        x,seeds=f['S'],f['seeds']
    with np.load(folder/'stage1.npz') as f:
        rho,random=f['rho'],f['random']
    weights=adjusted(x,rho)
    with np.load(folder/'ComInf.npz') as f: a=f['A']
    with np.load(folder/'predictions.npz') as f: pred=f['ComInf']
    for method,indices in [('Random',random),('Oracle',seeds),('NoReg',None)]:
        if indices is not None:
            hard=np.zeros_like(rho)
            hard[np.arange(len(x)),indices]=1
            dw=np.abs(adjusted(x,hard)-weights)
            dr=np.abs(hard-rho).sum(1)
        with np.load(folder/(method+'.npz')) as f: b=f['A']
        with np.load(folder/'predictions.npz') as f: binary=f[method if method!='NoReg' else 'NoRegDual']
        rows.append(dict(scale=row['scale'],graph=row['graph'],ratio=row['ratio'],control=method,
                         mean_rho_l1=dr.mean() if indices is not None else 0,
                         max_ipw_change=dw.max() if indices is not None else 0,
                         max_score_change=np.abs(a-b).max(),changed_scores=(a!=b).sum(),
                         flipped_edges=((binary|binary.T)!=(pred|pred.T)).sum()//2))
with (base/'tables/diagnostics.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
assert len(rows)==240
