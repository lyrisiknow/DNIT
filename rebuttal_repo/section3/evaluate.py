from run import np,base,p0,design,json,time
import sys

def evaluate(folder):
    info=json.loads((folder/'done.json').read_text())
    scale,graph,r=folder.name.split('_')
    i=int(graph)
    with np.load(folder/'inputs.npz') as data:
        x,c,prob,seeds,mask=[data[k] for k in ['S','C','prob','seeds','mask']]
    m,n=x.shape
    idx=np.triu_indices(n,1)
    true=prob[idx]>0
    same=c[idx[0]]==c[idx[1]]
    within=prob[idx][true&same]
    outside=prob[idx][true&~same]
    sizes=x.sum(1)
    assert x[np.arange(m),seeds].all() and m==design['scales'][scale][1]
    assert np.array_equal(mask,mask.T) and not mask.diagonal().any()
    assert np.array_equal(prob,prob.T)
    with np.load(folder/'stage1.npz') as f:
        rho=f['rho']
        assert np.allclose(rho.sum(1),1) and not rho[x==0].any()
        assert x[np.arange(m),f['random']].all()
    common=dict(scale=scale,graph=i,ratio=design['ratios'][int(r)],n=n,cascades=m,
                graph_seed=42+i,prob_seed=10042+i,seed_selection=9021+i,
                diffusion_seed=31000+i,model_seed=21021+i,random_seed=41000+i)
    spread=dict(**common,edges=int(true.sum()),inner_edges=len(within),within=within.mean(),
                between=outside.mean(),observed_ratio=within.mean()/outside.mean(),
                overall=prob[idx][true].mean(),largest_p=prob.max(),singleton=int((sizes==1).sum()),
                mean_size=sizes.mean(),sd_size=sizes.std(ddof=1),p10=np.percentile(sizes,10),
                median=np.median(sizes),p90=np.percentile(sizes,90),maximum=int(sizes.max()),
                total_seconds=info['total'],peak_MiB=info['peak_MiB'])
    rows=[]
    def record(name,edges,scores=None,hits=None,seconds=None,thresholds=None):
        roc,ap=p0.rank(true,scores) if scores is not None else (None,None)
        row=dict(**common,method=name,roc=roc,ap=ap,**p0.metrics(true,edges),
                 accuracy=hits[0] if hits else None,hits5=hits[1] if hits else None,
                 threshold_in=thresholds[0] if thresholds else None,
                 threshold_out=thresholds[1] if thresholds else None,
                 seconds=seconds,status='ok')
        rows.append(row)
    saved={}
    for model,variants in [('ComInf',['ComInf','RegGlobal']),('NoReg',['NoCommunity','NoRegDual']),
                           ('Random',['Random']),('Oracle',['Oracle'])]:
        with np.load(folder/(model+'.npz')) as f:a=f['A']
        assert np.isfinite(a).all() and not a[~mask].any()
        scores=np.maximum(a,a.T)[idx]
        for variant in variants:
            labels=np.zeros_like(c) if variant in ('NoCommunity','RegGlobal') else c
            edges,thresholds=p0.cut(a,mask,labels)
            saved[variant]=edges
            record(variant,(edges|edges.T)[idx],scores,info['hits'].get(model),
                   info[model]['seconds'],thresholds)
    start=time.monotonic()
    mi=p0.sim['fast_mi_and_prob'](x.T.astype(float))[1][idx]
    mi=mi/max(mi.max(),1e-12)
    shared=time.monotonic()-start
    for key,z in [('MI',mi),('MICommunity',mi+design['mi_bonus']*same)]:
        start=time.monotonic()
        edges=np.zeros(len(z),bool)
        edges[np.argsort(-z,kind='stable')[:round(.01*len(z))]]=True
        saved[key]=edges
        saved[key+'_scores']=z
        record(key,edges,z,seconds=shared+time.monotonic()-start)
    np.savez_compressed(folder/'predictions.npz',**saved)
    (folder/'metrics.json').write_text(json.dumps(dict(spread=spread,rows=rows)))

def baseline(folder):
    info=json.loads((folder/'metrics.json').read_text())
    times=json.loads((folder/'compare.json').read_text())
    with np.load(folder/'inputs.npz') as f:prob=f['prob']
    idx=np.triu_indices(len(prob),1)
    y=prob[idx]>0
    for key in ('TWIND','SIDN'):
        with np.load(folder/(key+'.npz')) as f:b=f['edges']
        row=dict(info['rows'][0])
        row.update(method=key,roc=None,ap=None,accuracy=None,hits5=None,threshold_in=None,threshold_out=None,
                   seconds=times[key],**p0.metrics(y,(b|b.T)[idx]))
        info['rows'].append(row)
    return info

if __name__=='__main__':
    for i in range(int(sys.argv[1]),40,int(sys.argv[2])):
        for scale in design['scales']:
            folder=base/'runs'/f'{scale}_{i//4:02}_{i%4}'
            if (folder/'done.json').exists() and not (folder/'metrics.json').exists():
                evaluate(folder)
                print(folder.name,flush=True)
