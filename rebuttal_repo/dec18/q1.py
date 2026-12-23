from pathlib import Path
import sys,os
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'e23'))
from measure import np,threshold,global_edges,p0,write,digest
from stats23 import read
def eval_one(d,path,scale,i,budget):
    with np.load(d) as f:c,p,mask=[f[k] for k in ('C','prob','mask')]
    a=np.load(path)['A']
    assert np.isfinite(a).all() and not a[~mask].any()
    ix=np.triu_indices(len(c),1)
    y=p[ix]>0
    roc,ap=p0.rank(y,np.maximum(a,a.T)[ix])
    row=dict(scale=scale,graph=i,budget=budget,sha=digest(d),roc=roc,ap=ap)
    for name,h in [('global',global_edges(a)),('dual',threshold(a,c)[0])]:
        metrics=p0.metrics(y,(h|h.T)[ix])
        for k in ['precision','recall','f1']:row[name+'_'+k]=metrics[k]
    for k in ['recall','f1']:row['delta_'+k]=row['dual_'+k]-row['global_'+k]
    return row

def collect(scale,budget):
    rows=[]
    old=read(base.parent/'tables/E1_small.csv')
    for i in range(10):
        if scale=='small':
            d=base.parent/'section3/runs'/f'small_{i:02}_0'
            path=d/'budget.npz'
        else:
            d=base/'runs'/f'lfr_{i}_1000_0'
            path=d/(budget+'.npz')
        row=eval_one(d/'inputs.npz',path,scale,i,budget)
        if scale=='small':
            assert old[i]['sha256']==row['sha']
            for k in ('ap','f1','recall'):
                np.testing.assert_allclose(row['ap' if k=='ap' else 'dual_'+k],float(old[i][k+'_long']),rtol=0,atol=1e-12)
        rows.append(row)
    write(f'R3_Q1_{scale}_{budget}',rows)
    print(scale,budget)
    for k in ['global_f1','dual_f1','delta_f1','global_recall','dual_recall','delta_recall','roc','ap']:
        a=np.array([r[k] for r in rows])
        print(k,a.mean(),(a>0).sum(),np.quantile(np.random.default_rng(719).choice(a,(20000,10)).mean(1),[.025,.975]))
if __name__=='__main__':collect(*sys.argv[1:])
