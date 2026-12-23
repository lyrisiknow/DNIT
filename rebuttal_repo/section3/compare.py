from run import base,p0,design,np,time,sys,json
import ast,math
import batch
sys.modules["native"]=batch

def sidn(s,fast=True):
    path=p0.repo/'baseline/SIDN.py'
    tree=ast.parse(path.read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='infer_sidn_network']
    entropy=batch.cached_score(s,True)
    if fast:
        score=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=='calculate_g_score')
        score.body=score.body[:1]+ast.parse('return entropy(target_idx,parents)').body
    env=dict(math=math,np=np,tqdm=lambda x,**kwargs:x,entropy=entropy)
    exec(compile(tree,str(path),'exec'),env)
    return env['infer_sidn_network'](s.astype(float)).astype(bool)

def compare(folder):
    if (folder/'compare.json').exists():return
    with np.load(folder/'inputs.npz') as f:s=f['S']
    times={}
    for name,method in [('TWIND',lambda s:p0.twind(s,'native')),('SIDN',sidn)]:
        start=time.monotonic()
        pred=method(s)
        times[name]=time.monotonic()-start
        np.savez_compressed(folder/(name+'.npz'),edges=pred)
        print(name,times[name],flush=True)
    (folder/'compare.json').write_text(json.dumps(times))
if __name__=='__main__':
    i=int(sys.argv[2])
    import fcntl
    folder=base/'runs'/f'{sys.argv[1]}_{i//4:02}_{i%4}'
    with (folder/'compare.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        compare(folder)
