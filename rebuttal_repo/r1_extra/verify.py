from score import *
import itertools,contextlib,io
def extract(file,names):
    p=root.parent.parent/'DNIT/mycode'/file
    t=ast.parse(p.read_text())
    t.body=[f for f in t.body if isinstance(f,ast.FunctionDef) and f.name in names]
    ns=dict(np=np,nx=nx)
    exec(compile(t,str(p),'exec'),ns)
    return ns
def main():
    total=0
    graphs={}
    counts={}
    for t in jobs():
        case,n,m,i=t
        d=folder(t)
        if not (d/'input.npz').exists():continue
        f=np.load(d/'input.npz')
        s,p,c=f['S'],f['prob'],f['C']
        ref=np.load(f'../section4/runs/lfr_{n}.npz')
        assert np.array_equal(c,ref['C']) and np.array_equal(p>0,ref['A'])
        assert s.shape==(m,n) and s[np.arange(m),f['seeds']].all()
        if case=='code':assert s.sum(1).min()>=3
        if case=='equal':
            a=np.load(folder(('two',n,m,i))/'input.npz')
            assert np.array_equal(a['seeds'],f['seeds']) and int(a['rng'])==int(f['rng'])
            within=c[:,None]==c
            q=within[p>0].mean()
            assert np.allclose(p/(1+q),a['prob']/np.where(within,2.,1.))
        if 'detected' in f:assert len(f['detected'])==n
        if (d/'CommonDetect.npz').exists() and (d/'CommonPlant.npz').exists():
            mask=np.load(d/'None.npz')['mask']
            for model in ('CommonPlant','CommonDetect'):assert np.array_equal(mask,np.load(d/(model+'.npz'))['mask'])
        ix=np.triu_indices(n,1)
        truth=p[ix]>0
        for file in d.glob('*.json'):
            if file.name=='meta.json':continue
            vals=json.loads(file.read_text())
            assert len(set(r['ap'] for r in vals))==1
            preds=np.load(d/(file.stem+'_pred.npz'))
            for r in vals:
                h=np.unpackbits(preds[r['rule']],count=len(truth)).astype(bool)
                assert all(metrics(truth,h)[k]==r[k] for k in ('tp','fp','tn','fn','precision','recall','f1'))
                total+=1
        counts[case]=counts.get(case,0)+1
    print('Inputs',counts,'verified discrete metrics',total)
    for key in ('ComInf','Fig5'):
        path=folder(('code',100,100,0))
        if not (path/(key+'.json')).exists():continue
        a=np.load(path/(key+'.npz'))['A'].astype(float)
        if key=='ComInf':
            name='post_processing_with_community'
            _,g=extract('model1.py',[name])[name](a,np.load(path/'input.npz')['C'])
        else:
            name='post_processing_global'
            _,g=extract('modelc.py',[name])[name](a)
        gold=nx.to_numpy_array(g)[np.triu_indices(100,1)]
        pred=np.load(path/(key+'_pred.npz'))['dual' if key=='ComInf' else 'global']
        assert np.array_equal(np.unpackbits(pred,count=len(gold)),gold)
        print(key,'PASS reference postprocessing')
if __name__=='__main__':main()
