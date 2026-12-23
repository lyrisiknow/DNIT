from score import *
sys.path.insert(0,str(root/'e23'))
import replay
from compare import sidn
from train import save
replay.compile_replay()
replay.here=base
(base/'ranks').mkdir(exist_ok=True)
def one(i):
    d,sha,c,p,x,s,mask=inputs('lfr',i,1000,2)
    ix=np.triu_indices(len(c),1)
    y=p[ix]>0
    mi=p0.sim['fast_mi_and_prob'](x.T.astype(float))[1][ix]
    mi/=max(mi.max(),1e-12)
    scores=dict(MI=mi,MICommunity=mi+.1*(c[ix[0]]==c[ix[1]]))
    for key in ['TWIND','SIDN']:
        path=d/(key+'.npz')
        if not path.exists():save(path,edges=sidn(x) if key=='SIDN' else p0.twind(x,'native'),sha=sha)
    replay.replay(d)
    for key in ['TWIND','SIDN']:
        with np.load(base/'ranks'/d.name/(key+'.npz')) as g:
            assert str(g['sha'])==sha
            t,gain=g['trace'],g['gain']
            z=np.full(p.shape,min(0.,gain.min(initial=0))-1)
            z[t[:,1].astype(int),t[:,0].astype(int)]=gain
            scores[key]=np.maximum(z,z.T)[ix]
    a,_,_=get(d,sha,'short',mask)
    scores['ComInf']=np.maximum(a,a.T)[ix]
    rows=[]
    for method,z in scores.items():
        assert np.isfinite(z).all()
        roc,ap=p0.rank(y,z)
        rows.append(dict(graph=i,sha=sha,method=method,roc=roc,ap=ap))
    ref=next(r for r in read('R3_1218_ratios.csv') if int(r['graph'])==i and r['ratio']=='1')
    assert ref['sha']==sha
    for k in ('roc','ap'):np.testing.assert_allclose(rows[-1][k],float(ref['short_'+k]),rtol=0,atol=1e-12)
    return rows
if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(4) as pool:
        rows=[r for group in pool.map(one,range(10),chunksize=1) for r in group]
    write('equal',rows)
    summary=[]
    for method in dict.fromkeys(r['method'] for r in rows):
        for k in ('roc','ap'):
            v=[r[k] for r in rows if r['method']==method]
            ref=[r[k] for r in rows if r['method']=='ComInf']
            summary.append(dict(method=method,key=k,**stats(v),**{'delta_'+a:b for a,b in stats(np.subtract(ref,v)).items()}))
    write('equal_summary',summary)
