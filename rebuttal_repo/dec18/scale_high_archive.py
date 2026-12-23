"""Run section5/scale.py in an isolated process with equal nodes and cascades."""
import os,sys,platform,json
from pathlib import Path
here=Path(__file__).resolve().parent
import fcntl
size=int(sys.argv[1])
assert size in (1000,5000,10000)
lock=(here/'runs'/'scale.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
out=here/'runs'/f'scale_{size}'
out.mkdir(exist_ok=True)
result=out/'result.json'
if result.exists():
    done=json.loads(result.read_text())
    assert (done['n'],done['cascades'],done['cap1'],done['cap2'],done['threads'])==(size,size,500,5000,8)
    print('Already complete',size)
    sys.exit(0)
source=here.parent/'section5'
sys.path.insert(0,str(source))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='8'
code=(source/'scale.py').read_text()
assert 'simulate(c,e,0,500)' in code
code=code.replace('simulate(c,e,0,500)','simulate(c,e,0,n)').replace('del p,e','truth=e; del p,e')
code=code[:code.index("Path(f'runs/scale_")]
assert 'model,50,.01' in code and 'model,100,.01' in code
code=code.replace('model,50,.01','model,500,.01').replace('model,100,.01','model,5000,.01')
code=code.replace("'stage1',False","'stage1',True").replace("'stage2',False","'stage2',True")
print('Limits 500 / 5000, CPU threads 8',flush=True)
print('simulation and inference',sys.argv[1],flush=True)
start_load=os.getloadavg()
exec(compile(code,str(source/'scale.py'),'exec'))
assert row['threads']==8
assert n==size==row['cascades']
assert 0<row['steps1']<=500 and 0<row['steps2']<=5000
row.update(cap1=500,cap2=5000)
assert not a[~mask].any()
np.savez_compressed(out/'scores.npz',A=a,mask=mask,truth=truth,S=s,C=c)
print('scores saved',n,flush=True)
del model,mask,s,pred
gc.collect()
idx=np.triu_indices(n,1)
scores=np.maximum(a,a.T)[idx]
y=truth[idx]
assert len(y)==n*(n-1)//2
pos=np.sort(scores[y])
neg=np.sort(scores[~y])
left=neg.searchsorted(pos)
right=neg.searchsorted(pos,side='right')
row['roc']=float(np.mean((left+right)/2/len(neg)))
assert np.isclose(p0.rank(y,scores)[0],row['roc'],atol=1e-12,rtol=0)
row['pairs']=len(y)
row['cpu']=next(l.split(':')[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
row['system']=platform.platform()
row['start_load']=start_load
result.with_suffix('.tmp').write_text(json.dumps(row,indent=2))
result.with_suffix('.tmp').replace(result)
print(row)
