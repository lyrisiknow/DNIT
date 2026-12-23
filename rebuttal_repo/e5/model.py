"""Independent LIPN sensitivity study, not author code. A[source,target]."""
import json
from pathlib import Path
import numpy as np
cfg=json.loads(Path(__file__).with_name('config.json').read_text())

def prune(x):
    m,n=x.shape
    p=x.mean(0)
    joint=x.T@x/m
    imi=np.zeros_like(joint)
    for a,b in [(1,1),(0,0),(0,1),(1,0)]:
        q=joint if a==b==1 else (1-p[:,None]-p+joint if a==b else
                                 (p[:,None] if a else p[None,:])-joint)
        expected=np.outer(p if a else 1-p,p if b else 1-p)
        ok=(q>1e-14)&(expected>0)
        val=q[ok]*np.log(q[ok]/expected[ok])
        imi[ok]+=val if a==b else -abs(val)
    h=sum(-z*np.log(np.maximum(z,1e-300)) for z in [p,1-p])
    den=h[:,None]+h
    score=np.divide(imi+imi.T,den,out=np.zeros_like(imi),where=den>0)
    z=score[np.triu_indices(n,1)]
    center=z.max()
    if center<=0:return np.zeros_like(score,bool),0.
    for _ in range(200):
        high=z>center/2
        new=z[high].mean()
        if new==center:break
        center=new
    low=z[~high]
    tau=float(low.max() if len(low) else z.min())
    mask=score>=tau
    np.fill_diagonal(mask,False)
    return mask,tau

def temperatures(literal):
    t=cfg['t0']
    k=1
    while (t<cfg['tf'] if literal else t>cfg['tf']):
        yield t
        t=cfg['t0']/(np.log(k+1)) if k<cfg['K'] else cfg['t0']*.99**k
        k+=1
        if k>2000:raise RuntimeError('temperature schedule')

def logprob(h):
    return np.log(np.maximum(-np.expm1(-h),cfg['floor']))

def fit(s,seed):
    x=s.astype(float)
    assert np.isin(x,[0.,1.]).all()
    m,n=x.shape
    mask,tau=prune(x)
    u,v=np.where(mask)
    assert len(u)>0
    rng=np.random.default_rng(seed)
    initial=rng.random(len(u))
    active=[np.flatnonzero(col) for col in x.T]
    count=(x.T@x)[u,v]
    mismatch=x.sum(0)[u]+x.sum(0)[v]-2*count
    assert np.all(mismatch>=0)
    def matrix(z):
        a=np.zeros((n,n))
        a[u,v]=z
        assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1 and not a.diagonal().any()
        return a
    def hazard(p):
        return x@(-np.log1p(-matrix(p)))
    on=x.astype(bool)
    n_empty=int((hazard(initial)[on]==0).sum())
    def loss(p):
        return float(-logprob(hazard(p)[on]).sum()-mismatch@np.log1p(-p))
    p=initial.copy()
    errors=[]
    for _ in range(cfg['em_max']):
        h=hazard(p)
        inv=np.zeros_like(h)
        valid=on&(h>0)
        inv[valid]=1/(-np.expm1(-h[valid]))
        hits=p*(x.T@inv)[u,v]
        new=np.minimum(hits/np.maximum(hits+m-count,cfg['floor']),1-cfg['floor'])
        errors.append(float(abs(new-p).max()))
        p=new
        if errors[-1]<cfg['em_tol']:break
    l0,lem=loss(initial),loss(p)
    start=p if lem<l0 else initial
    literal_rounds=len(list(temperatures(True)))
    assert literal_rounds==0
    current=start.copy()
    h=hazard(current)
    logq=np.log1p(-current)
    temp=np.repeat(list(temperatures(False)),cfg['L'])
    choices=rng.integers(len(u),size=len(temp))
    shifts=rng.normal(0,cfg['sigma'],size=len(temp))
    limit=-temp*np.log(np.maximum(rng.random(len(temp)),1e-300))
    obj=best=loss(start)
    accepted=uphill=best_at=0
    # Replay accepted changes only up to the best step, avoiding a dense copy per step.
    history=[]
    for step,(e,shift,bound) in enumerate(zip(choices,shifts,limit),1):
        candidate=min(1-cfg['floor'],max(0.,current[e]+shift))
        if candidate==current[e]:continue
        val=np.log1p(-candidate)
        delta=logq[e]-val
        change=mismatch[e]*delta
        if count[e]:
            a=active[u[e]]
            sub=(a[on[a,v[e]]],v[e])
            before=h[sub]
            after=np.maximum(0.,before+delta)
            if candidate==0:
                after[after<1e-14]=0
            change+=float((logprob(before)-logprob(after)).sum())
        if change>bound:continue
        current[e]=candidate
        logq[e]=val
        if count[e]:h[sub]=after
        obj+=change
        accepted+=1
        uphill+=int(change>0)
        history.append((e,candidate))
        if obj<best:
            best=obj
            best_at=step
            best_count=accepted
    optimum=start.copy()
    if best_at:
        for e,z in history[:best_count]:optimum[e]=z
    exact=loss(optimum)
    assert np.isclose(best,exact,atol=1e-5,rtol=1e-8),(best,exact)
    info=dict(seed=seed,tau=tau,candidates=len(u),empty_terms=n_empty,em_steps=len(errors),
        residual=errors[-1],converged=errors[-1]<cfg['em_tol'],initial_loss=l0,em_loss=lem,
        start='EM' if lem<l0 else 'initial',literal_rounds=literal_rounds,
        proposals=len(temp),accepted=accepted,uphill=uphill,best_at=best_at,best_loss=exact)
    return info,dict(start=matrix(start),annealed=matrix(optimum),mask=mask,residuals=errors)
