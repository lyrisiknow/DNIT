from pathlib import Path
import sys,csv,json,hashlib
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(base/'r1_extra'))
import data,train
from data import np,nx,root
sys.path.insert(0,str(base/'e1'))
from score import threshold,digest,p0,simulate
import ast
code=ast.parse((root/'score.py').read_text())
code.body=[x for x in code.body if isinstance(x,ast.FunctionDef) and x.name=='cut']
exec(compile(code,'score.py','exec'))
def fid(x):return hashlib.sha256(x.tobytes()).hexdigest()
def common(d,f,case,i,ratio,source):
    x,c,p,seeds=[f[k] for k in ('S','C','prob','seeds')]
    m,n=x.shape
    assert x[np.arange(m),seeds].all() and len(c)==n and np.array_equal(p,p.T) and not p.diagonal().any()
    u,v=np.where(np.triu(p>0,1))
    same=c[u]==c[v]
    return dict(batch=source,case=case,n=n,m=m,rep=i,ratio=ratio,folder=str(d.relative_to(base)),
        sha=digest(d/('input.npz' if source=='A' else 'inputs.npz')),topology=fid(p>0),sources=fid(seeds),
        labels=fid(c),diffusion=int(f['rng']) if source=='A' else 31000+i,activation=x.sum(1).mean(),
        within=p[u[same],v[same]].mean(),outside=p[u[~same],v[~same]].mean(),groups=len(np.unique(c)))
def record(meta,method,prob,a,h,rule,steps='',loops=0,kind='continuous',direct=False,reason=''):
    ix=np.where(~np.eye(len(prob),dtype=bool)) if direct else np.triu_indices(len(prob),1)
    y=prob[ix]>0
    def vec(z):
        if z.ndim==1:return z
        return z[ix] if direct else np.maximum(z,z.T)[ix]
    assert h.dtype==bool and len(vec(h))==len(y)
    if a is not None:
        assert np.isfinite(a).all()
        roc,ap=p0.rank(y,vec(a))
    else:roc=ap='未取得'
    return dict(**meta,method=method,domain='directed' if direct else 'union',rule=rule,steps=steps,
        loops_removed=loops,kind=kind,reason=reason,roc=roc,ap=ap,**p0.metrics(y,vec(h)))
def global_edges(a):
    z=a[~np.eye(len(a),dtype=bool)]
    grid=np.linspace(1e-6,.9,2000)
    counts=np.searchsorted(np.sort(z),grid)
    def err(t):return abs(np.sum(1.-z[z>=t])-np.sum(z[z<t]))
    return a>=min(grid[np.r_[True,np.diff(counts)!=0]],key=err)
def bcase(d):
    scale,i,r=d.name.split('_')
    i,r=int(i),int(r)
    ratio=[2,1.5,1,.5][r]
    f=np.load(d/'inputs.npz')
    c,p,x,seeds,mask=[f[k] for k in ('C','prob','S','seeds','mask')]
    for a,b in zip((c,p,x,seeds),simulate(scale,i,ratio)):np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(p0.prune(x)[0],mask)
    meta=common(d,f,scale,i,ratio,'B')
    info=json.loads((d/'done.json').read_text())
    old={row['method']:row for row in json.loads((d/'metrics.json').read_text())['rows']}
    rows=[]
    for key,dual,single in [('ComInf','ComInf','RegGlobal'),('NoReg','NoRegDual','NoCommunity')]:
        a=np.load(d/(key+'.npz'))['A']
        assert a.shape==mask.shape and not a[~mask].any()
        steps=f"{len(info['stage1'])-1}/{len(info[key]['loss'])-1}"
        for method,h,rule in [(dual,threshold(a,c)[0],'dual'),(single,global_edges(a),'global')]:
            row=record(meta,method,p,a,h,rule,steps)
            np.testing.assert_allclose([row[k] for k in ('roc','ap')],[old[method][k] for k in ('roc','ap')],atol=1e-12,rtol=0)
            rows.append(row)
    if r in (0,2):
        g=np.load(d/'predictions.npz')
        ix=np.triu_indices(len(c),1)
        mi=p0.sim['fast_mi_and_prob'](x.T.astype(float))[1][ix]
        mi=mi/max(mi.max(),1e-12)
        for key,z in [('MI',mi),('MICommunity',mi+.1*(c[ix[0]]==c[ix[1]]))]:
            np.testing.assert_array_equal(z,g[key+'_scores'])
            h=np.zeros(len(z),bool)
            h[np.argsort(-z,kind='stable')[:round(.01*len(z))]]=True
            np.testing.assert_array_equal(h,g[key])
            rows.append(record(meta,key,p,z,h,'top1%'))
    return rows
def acase(d):
    case,n,m,i=d.name.split('_')
    n,m,i=map(int,(n,m,i))
    f=np.load(d/'input.npz')
    x,p,c=f['S'],f['prob'],f['C']
    assert int(f['rng'])==1000000*n+100*m+i
    if 'ids' in f:
        env=dict(np=np,root=root)
        exec('def load(case):'+(root/'empirical.py').read_text().split('def load(case):')[1].split('def gen(')[0],env)
        load=env['load']
        for a,b in zip((f['ids'],c,f['directed']),load(case)):np.testing.assert_array_equal(a,b)
    else:
        topo=np.load(base/'section4/runs'/f'lfr_{n}.npz')
        assert np.array_equal(topo['C'],c) and np.array_equal(topo['A'],p>0)
    meta=common(d,f,case,i,dict(two=2,equal=1).get(case,''),'A')
    if case in ('two','equal') and m==1000:
        graph=x.T.astype(float)@x
        np.fill_diagonal(graph,0)
        detected=np.empty_like(c)
        for j,part in enumerate(nx.community.louvain_communities(nx.from_numpy_array(graph),weight='weight',resolution=1,seed=500+i)):
            detected[list(part)]=j
        np.testing.assert_array_equal(detected,f['detected'])
    rows=[]
    for key in ['ComInf','Fig5','Detected','None','CommonPlant','CommonDetect','DNIT_sample','PIND_proj','ComInfLong']:
        src=d/(key+'.npz')
        if not src.exists():continue
        with np.load(src) as pred:
            a=pred['A'].astype(float)
            mask=pred['mask']
            assert a.shape==mask.shape==(n,n) and mask.dtype==bool and not a[~mask].any()
            steps=len(pred['loss'])
        loops=np.count_nonzero(a.diagonal())
        np.fill_diagonal(a,0)
        labels=c if key in ('ComInf','ComInfLong','CommonPlant') else f['detected'] if key in ('Detected','CommonDetect') else None
        if case=='two' and m==1000 and key in ('ComInf','Detected','None'):
            np.testing.assert_array_equal(mask,train.prune(x.astype(float),labels if labels is not None else np.zeros_like(c)))
        if key=='PIND_proj':h=a>0; rule='positive'
        else:
            h,ts=cut(a,labels,key=='DNIT_sample')
            rule='dual' if len(ts)==2 else 'global'
        cur=dict(meta,groups=len(np.unique(labels)) if labels is not None else 0)
        row=record(cur,key,p,a,h,rule,steps,loops)
        if src.with_suffix('.json').exists():
            old=json.loads(src.with_suffix('.json').read_text())[0]
            np.testing.assert_allclose([row[k] for k in ('roc','ap','f1')],[old[k] for k in ('roc','ap','f1')],atol=1e-12,rtol=0)
        rows.append(row)
        if case in ('email','mastodon'):
            if key!='PIND_proj':
                t=ts[0] if len(ts)==1 else np.where(c[:,None]==c[None,:],*ts)
                h=a>=t
            if key=='ComInf':a,h=a.T,h.T
            rows.append(record(cur,key,f['directed'],a,h,rule,steps,loops,direct=True))
    return rows
def greedy_case(d):
    b=(d/'inputs.npz').exists()
    f=np.load(d/('inputs.npz' if b else 'input.npz'))
    if b:
        case,i,r=d.name.split('_')
        meta=common(d,f,case,int(i),1,'B')
    else:
        case,n,m,i=d.name.split('_')
        meta=common(d,f,case,int(i),2 if case=='two' else '','A')
    rows=[]
    for key in ['TWIND','SIDN','TENDS','K-Lifts']:
        path=d/(key+'.npz')
        if not path.exists():continue
        h=np.load(path)['edges']
        assert h.shape==f['prob'].shape and h.dtype==bool and not h.diagonal().any()
        ranks=here/'ranks'/d.name/path.name
        a=None
        kind='edges'
        if ranks.exists():
            with np.load(ranks) as g:
                assert str(g['sha'])==meta['sha']
                if key=='K-Lifts':a=g['lift'];kind='lift'
                else:
                    t=g['trace']
                    gain=g['gain']
                    a=np.full(h.shape,min(0.,gain.min(initial=0))-1.)
                    a[t[:,1].astype(int),t[:,0].astype(int)]=gain
                    assert len(t)==h.sum()
                    kind='gain'
        reason='重放未通过或未完成' if a is None else ''
        rows.append(record(meta,key,f['prob'],a,h,'native',kind=kind,reason=reason))
        if case in ('email','mastodon') and key!='K-Lifts':
            rows.append(record(meta,key,f['directed'],a,h,'native',kind=kind,direct=True,reason=reason))
    return rows
def write(name,rows):
    with (base/'tables'/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        a=sorted((root/'runs').glob('*_*_*_*'))
        b=sorted((base/'section3/runs').glob('*_*_*'))
        extra=sorted((here/'runs').glob('two_*'))
        fn,dirs={'a':(acase,a),'b':(bcase,b),'extra':(acase,extra),'rank':(greedy_case,a+extra+[d for d in b if d.name.endswith('_2')])}[mode]
        out=here/mode
        out.mkdir(exist_ok=True)
        for d in dirs:
            path=out/(d.name+'.json')
            if path.exists() and mode!='rank' and not (mode=='a' and (d.name.startswith(('code_1000_1500_',)))):continue
            rows=fn(d)
            path.write_text(json.dumps(rows,default=lambda x:x.item()))
            print(d.name,len(rows),flush=True)
