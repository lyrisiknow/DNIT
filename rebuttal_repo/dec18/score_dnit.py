from score import *
rows=[]
for i in range(10):
    src=root/f'section3/runs/medium_{i:02}_0/inputs.npz'
    with np.load(src) as f:p=f['prob'].astype(float)
    with np.load(base/f'runs/dnit_{i}/scores.npz') as f:
        assert str(f['sha'])==digest(src)
        a=f['A']
        assert not a[f['mask']==0].any() and not a.diagonal().any()
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1
        loss=f['loss']
        assert np.isfinite(loss).all()
        stale=0
        best=np.inf
        for v in loss:
            if v<best-1e-4:best,stale=v,0
            else:stale+=1
        assert stale==10 or len(loss)==10000
    mask=(p>0)&~np.eye(len(p),dtype=bool)
    e=(a-p)[mask]
    rows.append(dict(graph=i,sha=digest(src),steps=len(loss),edges=len(e),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2))))
write('dnit',rows)
write('dnit_summary',[dict(key=k,**stats([r[k] for r in rows])) for k in ('mae','rmse')])
