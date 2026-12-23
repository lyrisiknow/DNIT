import csv,json,itertools
import numpy as np
from p0 import R,D,rank,metrics,cut,cfg
def save(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k:'NA' if v is None else v for k,v in r.items()})

runs=[]; diag=[]; costs=[]; cuts=[]
paired=R/'paired'
for i in range(cfg['replicates']):
    name=f'g{i:02}'
    f=paired/(name+'.json')
    if not f.exists():
        print('pending',name)
        continue
    info=json.loads(f.read_text())
    with np.load(f.with_suffix('.npz')) as z:
        n=cfg['n']
        assert z['S'].shape==(cfg['cascades'],n)
        p=z['prob'];mask=z['mask'];a=z['A'];c=z['C']
        assert np.array_equal(p,p.T) and not p.diagonal().any()
        assert not a[~mask].any() and np.isfinite(a).all()
        np.testing.assert_allclose(z['rho'].sum(1),1,atol=2e-6)
        assert not z['rho'][z['S']==0].any()
        assert np.array_equal(cut(a,mask,c)[0],z['ComInf'])
        sel=np.triu_indices(n,1)
        y=p[sel]>0
        for r in info['rows']:
            b=z[r['method']]
            check=metrics(y,(b|b.T)[sel])
            assert all(v==r[k] for k,v in check.items())
            assert sum(r[k] for k in ['tp','fp','fn','tn'])==n*(n-1)//2
            runs.append(dict(r,peak_pair_mib=info['peak_mib'],total_pair_seconds=info['total']))
        cost=dict(graph=name,mean_degree=2*y.sum()/n,communities=len(np.unique(c)),candidates=mask[sel].sum(),retained_true=(mask[sel]&y).sum(),singletons=(z['S'].sum(1)==1).sum(),stage1=info['steps'][0],stage2=info['steps'][1],train=info['train'],t_in=info['thresholds'][0],t_out=info['thresholds'][1])
        costs.append(cost)
        scores=np.maximum(a,a.T)[sel]
        auc,ap=rank(y,scores)
        assert auc==info['rows'][0]['roc_auc'] and ap==info['rows'][0]['ap']
        # All-one partition gives a single occupied domain, with weight 1.
        global_edges,global_ts=cut(a,mask,np.zeros_like(c))
        split=z['ComInf']
        for rule,pred in [('global',global_edges),('community',split)]:
            agg=(pred|pred.T)[sel]
            cuts.append(dict(graph=name,rule=rule,threshold_in=global_ts[0] if rule=='global' else info['thresholds'][0],threshold_out=global_ts[0] if rule=='global' else info['thresholds'][1],roc_auc=auc,ap=ap,**metrics(y,agg)))
        for t in [.01,.05,.1,.2,.5]:
            diag.append(dict(graph=name,threshold=t,roc_auc=auc,ap=ap,**metrics(y,scores>=t)))
        for key,s in [('ComInf_raw_upper',a[sel]),('TWIND_binary_upper',z['TWIND'][sel])]:
            aa,bb=rank(y,s)
            diag.append(dict(graph=name,threshold=key,roc_auc=aa,ap=bb,**{k:None for k in check}))
if not runs: raise SystemExit('No completed pairs')
save(D/'tables/thresholds.csv',cuts)
save(R/'runs.csv',runs);save(D/'tables/diagnostic.csv',diag);save(D/'tables/costs.csv',costs)
summary=[]
for key in ['f1','mcc','precision','recall','roc_auc','ap','seconds']:
    values=np.array([r[key] for r in runs],float).reshape(-1,2)
    for j,method in enumerate(['ComInf','TWIND','ComInf-TWIND']):
        v=values[:,j] if j<2 else values[:,0]-values[:,1]
        v=v[np.isfinite(v)]
        if len(v)==0:continue
        n=len(v)
        rng=np.random.default_rng(771)
        lo,hi=np.quantile(rng.choice(v,(20000,n)).mean(1),[.025,.975]) if n>1 else (None,None)
        pval=None
        if j==2 and key=='f1' and n==cfg['replicates']:
            perms=np.array(list(itertools.product([-1,1],repeat=n)))
            pval=np.mean(np.abs(perms@v)>=abs(v.sum())-1e-12)
        summary.append(dict(metric=key,method=method,n=n,mean=v.mean(),sd=v.std(ddof=1) if n>1 else None,lo95=lo,hi95=hi,p_two_sided=pval))
v=np.array([b['f1']-a['f1'] for a,b in zip(cuts[::2],cuts[1::2])])
lo,hi=np.quantile(np.random.default_rng(771).choice(v,(20000,len(v))).mean(1),[.025,.975])
summary.append(dict(metric='f1',method='community-global (fixed A)',n=len(v),mean=v.mean(),sd=v.std(ddof=1) if len(v)>1 else None,lo95=lo,hi95=hi,p_two_sided=None))
save(R/'summary.csv',summary)
hist=[]
for mode,ref in [('ComInf_raw_upper',(.5613,.0391)),('TWIND_binary_upper',(.5559,.0533))]:
    for k,old in zip(['roc_auc','ap'],ref):
        vals=[r[k] for r in diag if r['threshold']==mode]
        hist.append(dict(diagnostic=mode,metric=k,old=old,new=np.mean(vals),delta=np.mean(vals)-old,n=len(vals)))
save(D/'tables/history_diagnostic.csv',hist)
print('verified',len(costs),'paired graphs')
