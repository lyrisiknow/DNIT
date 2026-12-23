from experiment import *
from audit import save
from community_threshold_reference import post_processing_with_community
import io,contextlib
def cutoff(a,c):
    same=c[:,None]==c
    outside=~same
    np.fill_diagonal(same,False)
    ratio=np.clip(a[same].mean()/(a[outside].mean()+1e-9),1.,5.)
    pred=np.zeros_like(same)
    ts=[]
    grid=np.linspace(1e-6,.9,2000)
    for dom,b in [(same,ratio),(outside,1.)]:
        # Monotone signed imbalance. Only the two neighboring partitions can minimize it.
        v=a[dom]
        left,right=0,len(grid)
        def imbalance(t):
            return np.sum(1.-v[v>=t])-b*np.sum(v[v<t])
        while left<right:
            mid=(left+right)//2
            if imbalance(grid[mid])>0:left=mid+1
            else:right=mid
        k=min(range(max(0,left-1),min(left+1,len(grid))),key=lambda j:abs(imbalance(grid[j])))
        lower=v[v<grid[k]]
        t=grid[np.searchsorted(grid,lower.max(),side='right') if len(lower) else 0]
        ts.append(t)
        pred[dom]=v>=t
    if len(c)==100:
        with contextlib.redirect_stdout(io.StringIO()):
            avg,g=post_processing_with_community(a,c)
        assert avg==sum(ts)/2 and np.array_equal(nx.to_numpy_array(g)>0,pred|pred.T)
    return pred,ts

def evaluate(job):
    scale,i,mode=job
    f=inputs(scale,i)
    s,c,p,seeds=[f[k] for k in ['S','C','prob','seeds']]
    directed=scale=='mast'
    x=visible(s,c,i,mode)
    valid=x.any(1)
    observed=x[valid]
    z=labels(observed,c,i,mode)
    if scale=='medium':
        a=np.load(f'../section3/runs/medium_{i:02}_0/ComInf.npz')['A']
        mask=f['mask']
    else:
        r=np.load(f'runs/{scale}_{i}_{mode}.npz')
        assert np.array_equal(observed,r['X']) and np.array_equal(r['C'],z)
        a,mask=r['A'],r['mask']
    assert np.array_equal(mask,p0.prune(observed)[0]) and not a[~mask].any()
    if mode=='noise':assert (z!=c).sum()==10
    if scale=='small' and mode=='full':
        assert np.allclose(a,np.load(f'../section3/runs/small_{i:02}_0/ComInf.npz')['A'])
    if directed:
        pred,ts=(a>=.1)&mask,[.1,.1]
    else:
        pred,ts=cutoff(a,z)
    mi=p0.sim['fast_mi_and_prob'](observed.T.astype(float))[1]
    ix=np.triu_indices(len(c),1)
    h=np.zeros_like(mask)
    order=np.argsort(-mi[ix],kind='stable')[:round(.01*len(ix[0]))]
    h[ix[0][order],ix[1][order]]=1
    info=dict(scale=scale,rep=i,mode=mode)
    stats=dict(**info,groups=len(set(z)),records=s.sum(),hidden=s.sum()-x.sum(),empty=(~valid).sum(),seed_hidden=(x[np.arange(len(x)),seeds]==0).sum(),mask=mask.sum(),tin=ts[0],tout=ts[1])
    rows=[]
    same=c[:,None]==c
    off=~np.eye(len(c),dtype=bool)
    for method,score,binary in [('ComInf',a,pred),('MI',mi,h|h.T)]:
        for scope,domain in [('all',off),('in',same&off),('out',~same)]:
            truth=p[domain]
            y=truth>0
            val=score[domain]
            guess=binary[domain]
            roc,ap=p0.rank(y,val)
            row=dict(**info,method=method,scope=scope,pairs=len(y),positives=y.sum(),rate=y.mean(),ap=ap,roc=roc,**p0.metrics(y,guess))
            for key,idx in [('edges',y),('pairs',slice(None))]:
                d=val[idx].astype(float)-truth[idx]
                row['mae_'+key]=abs(d).mean() if method=='ComInf' else ''
                row['rmse_'+key]=np.sqrt((d*d).mean()) if method=='ComInf' else ''
            rows.append(row)
    if not directed:
        y=p[ix]>0
        stats.update(ap=p0.rank(y,np.maximum(a,a.T)[ix])[1],**p0.metrics(y,(pred|pred.T)[ix]))
    print(job,flush=True)
    return stats,rows
if __name__=='__main__':
    jobs=[('small',i,m) for i in range(10) for m in ['full','noise','detect']]+[('medium',i,'full') for i in range(10)]
    if 'mast' in sys.argv:jobs=[('mast',i,m) for i in range(3) for m in modes]
    with get_context('fork').Pool(5) as pool:data=pool.map(evaluate,jobs,chunksize=1)
    kind='mast' if 'mast' in sys.argv else 'lfr'
    save(kind+'_runs',[x for x,y in data])
    save(kind+'_scores',[r for x,y in data for r in y])
