from data import *
import csv,ast,json,math
path=root.parent/'scripts/p0.py'
tree=ast.parse(path.read_text())
tree.body=[z for z in tree.body if isinstance(z,ast.FunctionDef) and z.name in ['rank','metrics']]
exec(compile(tree,str(path),'exec'))
def save(name,rows):
    if not rows:return
    with open('tables/'+name+'.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def cut(a,c=None,dnit=False):
    off=~np.eye(len(a),dtype=bool)
    grid=np.linspace(1e-5,.5,10000) if dnit else np.linspace(1e-6,.9,2000)
    groups=[(off,1.)]
    if c is not None and len(np.unique(c))>1:
        same=c[:,None]==c
        inside=off&same
        outside=~same
        ratio=np.clip(a[inside].mean()/(a[outside].mean()+1e-9),1.,5.)
        groups=[(inside,ratio),(outside,1.)]
    edges=np.zeros_like(off)
    ts=[]
    for mask,b in groups:
        v=a[mask]
        v=v[v>0]
        if not len(v):
            ts.append(float(grid[0]))
            continue
        # Bins give the FP and FN sums for all thresholds at once.
        bins=np.searchsorted(grid,v,side='right')
        cnt=np.bincount(bins,minlength=len(grid)+1)
        weight=np.bincount(bins,weights=v,minlength=len(grid)+1)
        diff=(cnt-weight)[::-1].cumsum()[::-1][1:]-b*weight.cumsum()[:-1]
        j=abs(diff).argmin()
        ts.append(float(grid[j]))
        edges[mask]=a[mask]>=grid[j]
    return edges|edges.T,ts
def work(t):
    case,n,m,i=t
    d=folder(t)
    if not (d/'input.npz').exists():return
    f=np.load(d/'input.npz')
    p=f['prob']
    c=f['C']
    ix=np.triu_indices(n,1)
    y=p[ix]>0
    inner=(c[ix[0]]==c[ix[1]])&y
    outside=(~inner)&y
    if not (d/'meta.json').exists():
        x=f['S']
        assert x[np.arange(m),f['seeds']].all()
        z=f['detected'] if 'detected' in f else None
        stats=dict(case=case,n=n,m=m,rep=i,source_rng=int(f['rng']),attempts=int(f['attempted']),rejected=1-m/int(f['attempted']),size=float(x.sum(1).mean()),in_p=float(p[ix][inner].mean()),out_p=float(p[ix][outside].mean()),mean_p=float(p[ix][y].mean()),groups=len(np.unique(c)),detected=len(np.unique(z)) if z is not None else None)
        (d/'meta.json').write_text(json.dumps(stats))
    for key in ['ComInf','ComInfLong','Fig5','Detected','None','CommonPlant','CommonDetect','TWIND','SIDN','TENDS','K-Lifts','PIND_proj','DNIT_sample']:
        file=d/(key+'.npz')
        dest=d/(key+'.json')
        if not file.exists() or (dest.exists() and dest.stat().st_mtime>=file.stat().st_mtime):continue
        a=np.load(file)
        order=key not in ('TWIND','SIDN','TENDS','K-Lifts')
        roc=ap=upper_ap=upper_roc=None
        out={}
        if order:
            z=a['A'].astype(float)
            assert np.isfinite(z).all() and not z[~a['mask']].any()
            np.fill_diagonal(z,0)
            roc,ap=rank(y,np.maximum(z,z.T)[ix])
            upper_roc,upper_ap=rank(y,z[ix])
            if key in ('ComInf','ComInfLong','Detected','CommonPlant','CommonDetect'):
                labels=c if key in ('ComInf','CommonPlant') else f['detected']
                out['dual']=cut(z,labels)
            if key=='PIND_proj':out['positive']=((z>0)|(z.T>0),[0.])
            else:out['global']=cut(z,dnit=key=='DNIT_sample')
        else:
            h=a['edges'].astype(bool)
            out['binary']=(h|h.T,[])
        rows=[]
        preds={}
        for rule,(h,ts) in out.items():
            h=h[ix]
            preds[rule]=np.packbits(h)
            rows.append(dict(case=case,n=n,m=m,rep=i,method=key,rule=rule,roc=roc,ap=ap,upper_roc=upper_roc,upper_ap=upper_ap,thresholds=ts,steps=len(a['loss']) if 'loss' in a else None,best=int(a['chosen']) if 'chosen' in a else None,**metrics(y,h)))
        np.savez_compressed(d/(key+'_pred.npz'),**preds)
        dest.write_text(json.dumps(rows,default=lambda z:z.item()))
    print(d,flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(int(sys.argv[1])) as pool:pool.map(work,list(jobs()),chunksize=1)
