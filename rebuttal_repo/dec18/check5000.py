"""Verify revised LFR results and paired sensitivity on the same inputs."""
from score import *
from train import torch
import ast
def loadfn(path,name):
    tree=ast.parse(path.read_text())
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name]
    exec(compile(tree,str(path),'exec'),globals())
loadfn(root/'e1/score.py','threshold')
loadfn(root/'e23/measure.py','global_edges')
def report(name,rows,group,fields):
    write(name,rows)
    data=[]
    for g in dict.fromkeys(r[group] for r in rows):
        subset=[r for r in rows if r[group]==g]
        assert len(subset)==10
        for key in fields:
            data.append({group:g,'key':key,**stats([r[key] for r in subset])})
    write(name+'_summary',data)
def verify(d,tag,sha,mask):
    a,n,j=get(d,sha,tag,mask)
    assert 0<n<=5000
    with np.load(d/'stage1.npz') as f:
        assert str(f['sha'])==sha and 0<len(f['loss'])-1<=500
        n1=len(f['loss'])-1
        j1=np.argmin(f['loss'])
    with np.load(d/(tag+'.npz')) as f:
        if (d/(('random' if tag=='random5000' else 'long')+'.npz')).exists():
            with np.load(d/(('random' if tag=='random5000' else 'long')+'.npz')) as old:
                if tag=='random5000':np.testing.assert_array_equal(f['chosen'],old['chosen'])
                else:assert f['chosen'].size==0
                np.testing.assert_allclose(f['loss'],old['loss'][:n+1],atol=1e-6,rtol=1e-5)
    return a,dict(stage1=n1,best1=j1,steps=n,best=j)
def lfr():
    ratios=[]
    comparisons=[]
    seeds=[]
    ref={r['sha']:r for r in read('R3_1218_ratios.csv')}
    old={r['sha']:r for r in read('R3_1218_seeds.csv')}
    for i in range(10):
        for r,ratio in enumerate([2,1.5,1,.5]):
            d,sha,c,p,x,s,mask=inputs('lfr',i,1000,r)
            a,h=verify(d,'post5000',sha,mask)
            roc,ap=rank(p,a)
            assert float(ref[sha]['ratio'])==ratio
            if r==0:
                default=(roc,ap)
                y=p[np.triu_indices(len(c),1)]>0
                row=dict(graph=i,sha=sha,setting='default',delta_ap=ap-float(ref[sha]['mic_ap']),delta_roc=roc-float(ref[sha]['mic_roc']))
                for label,z in [('global',global_edges(a)),('dual',threshold(a,c)[0])]:
                    row[label+'_f1']=p0.metrics(y,(z|z.T)[np.triu_indices(len(c),1)])['f1']
                row['delta_f1']=row['dual_f1']-row['global_f1']
                comparisons.append(row)
            ratios.append(dict(graph=i,sha=sha,ratio=ratio,roc=roc,ap=ap,delta_roc=roc-default[0],delta_ap=ap-default[1],**h))
    report('5000_ratios',ratios,'ratio',['roc','ap','delta_roc','delta_ap'])
    report('5000_q1',comparisons,'setting',['global_f1','dual_f1','delta_f1','delta_ap','delta_roc'])
def seeds():
    seeds=[]
    old={r['sha']:r for r in read('R3_1218_seeds.csv')}
    check={r['sha']:float(r['ap']) for r in read('R3_1218_5000_ratios.csv')}
    for i in range(10):
        for m in (500,1000,1500,2000,2500):
            d,sha,c,p,x,s,mask=inputs('lfr',i,m)
            a,h=verify(d,'post5000',sha,mask)
            b,hb=verify(d,'random5000',sha,mask)
            ap=rank(p,a)[1]
            rand=rank(p,b)[1]
            if m==1000:assert ap==check[sha]
            prev=old[sha]
            seeds.append(dict(graph=i,m=m,sha=sha,**h,random_steps=hb['steps'],random_best=hb['best'],top1=float(prev['top1']),hits5=float(prev['hits5']),ap=ap,random=rand,delta=ap-rand,vs_long=ap-float(prev['ap']),random_vs_long=rand-float(prev['random'])))
    report('5000_seeds',seeds,'m',['top1','hits5','ap','random','delta','vs_long','random_vs_long'])
def edges():
    rows=[]
    for i in range(10):
        src=root/f'section3/runs/medium_{i:02}_0/inputs.npz'
        with np.load(src) as f:
            p,c,x=f['prob'],f['C'],f['S']
        true=(p>0)&~np.eye(len(c),dtype=bool)
        same=c[:,None]==c[None,:]
        for name in ('DNIT','ComInf'):
            if name=='DNIT':
                with np.load(base/f'runs/dnit_{i}/scores.npz') as f:
                    assert str(f['sha'])==digest(src)
                    a=f['A']
                    assert not a[f['mask']==0].any()
                    steps=len(f['loss'])
                    assert np.isfinite(f['loss']).all()
            else:
                d,sha,cc,pp,xx,s,mask=inputs('lfr',i,1500)
                for u,v in [(cc,c),(pp,p),(xx,x)]:np.testing.assert_array_equal(u,v)
                a,h=verify(d,'post5000',sha,mask)
                steps=h['steps']
            assert np.isfinite(a).all() and a.min()>=0 and a.max()<=1 and not a.diagonal().any()
            err=a[true].astype(float)-p[true]
            row=dict(graph=i,method=name,steps=steps,edges=true.sum(),mae=np.abs(err).mean(),rmse=np.sqrt((err**2).mean()),in_recall='',out_recall='')
            if name=='ComInf':
                _,ts=threshold(a,c)
                for label,domain,t in zip(('in','out'),(same,~same),ts):
                    row[label+'_recall']=(a[true&domain]>=t).mean()
            rows.append(row)
    report('5000_edges',rows,'method',['mae','rmse'])
    report('5000_recall',[r for r in rows if r['method']=='ComInf'],'method',['in_recall','out_recall'])
def noise():
    rows=[]
    for tag in ('false_ratio0_0','false_ratio2_0.3','missing_ratio2_0.3'):
        with np.load(root/f'budget5000/runs/{tag}/result.npz') as f:
            roc,ap=rank(f['truth'],f['A'])
            if not rows:default=ap
            rows.append(dict(tag=tag,sha=str(f['sha']),stage1=len(f['loss'])-1,best1=np.argmin(f['loss']),steps=len(f['loss2'])-1,best=np.argmin(f['loss2']),roc=roc,ap=ap,drop=default-ap))
    write('5000_noise',rows)
if __name__=='__main__':
    for k in sys.argv[1:]:
        {'seeds':seeds,'edges':edges,'noise':noise,'lfr':lfr}[k]()
        print(k,'verified',flush=True)
