from pathlib import Path
import sys,ast,hashlib,traceback
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(base/'r1_extra'))
from baselines import *
import batch
def compile_replay():
    # Preserve candidate ordering, pruning and stopping from the saved protocols.
    code=(root/'baselines.py').read_text()
    code=code[code.index('def greedy'):code.index('def run(')]
    code=code.replace('parents=[]','previous=best if mode else (lf[int(x[:,i].sum())]+lf[m-int(x[:,i].sum())]-lf[m+1])*np.log2(np.e)\n        parents=[]')
    code=code.replace('parents.append','trace.append((i,int(cand[j]),len(parents),previous,best))\n            previous=best\n            parents.append')
    exec(code,globals())
    path=base.parent/'DNIT/baseline/SIDN.py'
    code=path.read_text().replace('best_cand = None','previous=best_g\n            best_cand = None').replace('current_fi.append(best_cand)','trace.append((i,best_cand,len(current_fi),previous,best_g))\n                current_fi.append(best_cand)')
    tree=ast.parse(code)
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='infer_sidn_network']
    fn=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='calculate_g_score')
    fn.body=fn.body[:1]+ast.parse('return entropy(target_idx,parents)').body
    globals()['tqdm']=lambda x,**kw:x
    exec(compile(tree,str(path),'exec'),globals())
def replay(d):
    global trace,entropy
    inp=d/('inputs.npz' if (d/'inputs.npz').exists() else 'input.npz')
    sha=hashlib.sha256(inp.read_bytes()).hexdigest()
    f=np.load(inp)
    s=f['S']
    m,n=s.shape
    out=here/'ranks'/d.name
    out.mkdir(exist_ok=True)
    for key in ('K-Lifts','TWIND','SIDN','TENDS'):
        src=d/(key+'.npz')
        dest=out/src.name
        if not src.exists() or dest.exists():continue
        try:
            trace=[]
            if key=='K-Lifts':
                ids=f['seeds']
                a=np.zeros((n,n))
                np.add.at(a,ids,s)
                cnt=np.bincount(ids,minlength=n)
                a=a/np.maximum(cnt[:,None],1)-s.mean(0)
                a[cnt==0]=-1e9
                ix=np.triu_indices(n,1)
                k=(f['prob'][ix]>0).sum()
                z=np.maximum(a,a.T)[ix]
                order=np.argsort(-z,kind='stable')[:k]
                pred=np.zeros_like(a,bool)
                pred[ix[0][order],ix[1][order]]=True
                fields=dict(lift=a)
            else:
                if key=='SIDN':
                    entropy=batch.cached_score(s,True)
                    pred=infer_sidn_network(s.astype(float)).astype(bool)
                else:pred=greedy(s.astype(float),int(key=='TENDS'))
                t=np.array(trace,dtype=float).reshape(-1,5)
                assert np.isfinite(t).all() and len(t)==pred.sum()
                gain=(t[:,4]-t[:,3])*(-1 if key=='SIDN' else 1)
                assert (gain[(t[:,2]>0) | (key!='TWIND')]>0).all()
                fields=dict(trace=t,gain=gain)
            assert np.array_equal(pred,np.load(src)['edges']), (key,int((pred!=np.load(src)['edges']).sum()))
            np.savez_compressed(out/'temp.npz',sha=sha,**fields)
            (out/'temp.npz').replace(dest)
            print('verified',d.name,key,flush=True)
        except Exception:
            print('FAILED',d.name,key,flush=True)
            traceback.print_exc()
if __name__=='__main__':
    compile_replay()
    dirs=sorted((root/'runs').glob('code_1000_1500_*'))
    dirs+=sorted((base/'section3/runs').glob('*_*_2'))
    dirs+=sorted(d.parent for d in (root/'runs').glob('*/TWIND.npz') if d.parent not in dirs)
    if 'extra' in sys.argv:dirs=sorted((here/'runs').glob('two_*'))
    with get_context('fork').Pool(3) as pool:pool.map(replay,dirs,chunksize=1)
