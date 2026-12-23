"""Run from any directory. Score the three archived ComInf empirical networks."""
from pathlib import Path
import numpy as np, json, csv

root = Path(__file__).resolve().parents[1]
source = root.parent/'DNIT/result/supplied_result/results_method/20261015T061010_607068Z'
grid = np.linspace(1e-6, .9, 2000)
def cutoff(z,b):
    # J(t) = |#selected - sum(all) - (b-1)*sum(omitted)|.
    z=np.sort(z.astype(float))
    prefix=np.r_[0.,np.cumsum(z)]
    k=np.searchsorted(z,grid)
    loss=abs(len(z)-k-prefix[-1]-(b-1)*prefix[k])
    j=len(grid)-1-loss[::-1].argmin()
    t=grid[j]
    assert np.isclose(loss[j],abs((1-z[z>=t]).sum()-b*z[z<t].sum()),atol=1e-8)
    return t

def counts(y,h):
    tp=int((y & h).sum())
    return np.array([tp,int(h.sum())-tp,int(y.sum())-tp])

def f1(n):
    tp,fp,fn=n
    return 2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.

def write(name,rows):
    with (root/'tables'/('R3_Q1_real_'+name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

summary,details,thresholds=[],[],[]
for name in ('workplace','eu','mastodon'):
    path,=(source/name).glob('*.npz')
    meta=json.loads(path.with_suffix('.json').read_text())
    directed=meta['directed']
    with np.load(path) as f:
        a=f['A']
        y=f['true_adjacency'].astype(bool)
        c=f['community_labels']
        mask=f['candidate_mask'].astype(bool)
        assert f['snapshots'].shape==(meta['n_sim'],len(c))
    print(name,a.shape,c.shape,mask.sum(),y.sum(),flush=True)
    assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    np.fill_diagonal(mask,False)
    np.fill_diagonal(y,False)
    assert y.sum()==meta['n_edges']*(1 if directed else 2)
    if not directed:assert np.array_equal(y,y.T)
    labels,c=np.unique(c,return_inverse=True)
    c=c.ravel()
    g=len(labels)
    assert g==meta['n_communities']
    u,v=np.where(mask)
    z=a[u,v].astype(float)
    same=c[u]==c[v]
    ratio=np.clip(z[same].mean()/(z[~same].mean()+1e-9),1,5)
    pair=c[u]*g+c[v]
    if not directed:pair=np.minimum(pair,c[v]*g+c[u])
    for method,group in [('global',np.zeros(len(z),int)),('dual',same.astype(int)),('pair',pair)]:
        order=np.argsort(group,kind='stable')
        parts=np.split(order,1+np.flatnonzero(np.diff(group[order])))
        h=np.zeros_like(y)
        for ix in parts:
            b=ratio if method!='global' and same[ix[0]] else 1.
            t=cutoff(z[ix],b)
            h[u[ix],v[ix]]=z[ix]>=t
            thresholds.append(dict(dataset=name,method=method,group=group[ix[0]],size=len(ix),weight=b,t=t))
        if not directed:h=h|h.T
        per=[]
        for i,label in enumerate(labels):
            n=counts(y[c==i],h[c==i])
            per.append(n)
            details.append(dict(dataset=name,method=method,source=label,tp=n[0],fp=n[1],fn=n[2],f1=f1(n)))
        total=counts(y,h)
        assert np.array_equal(total,np.sum(per,axis=0))
        if not directed:
            total=counts(np.triu(y,1),np.triu(h,1))
            assert np.array_equal(total*2,np.sum(per,axis=0))
        assert np.isclose(f1(total),f1(np.sum(per,axis=0)))
        row=dict(dataset=name,cascades=meta['n_sim'],directed=directed,communities=g,method=method,groups=len(parts),
                 macro=np.mean([f1(n) for n in per]),micro=f1(total),tp=total[0],fp=total[1],fn=total[2])
        print(method,row['macro'],row['micro'],flush=True)
        summary.append(row)
write('summary',summary)
write('communities',details)
write('thresholds',thresholds)
