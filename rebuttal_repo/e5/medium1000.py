"""Independent-v1 annealed variant, using the exact Medium Q1 inputs and scoring."""
from run import base, cfg, fit, np, hashlib, json, time
from multiprocessing import get_context
from pathlib import Path
import csv,ast
root=base.parent
dest=base/'medium1000'
dest.mkdir(exist_ok=True)
version=hashlib.sha256((base/'config.json').read_bytes()+(base/'model.py').read_bytes()).hexdigest()
def task(i):
    d=root/f'dec18/runs/lfr_{i}_1000_0'
    out=dest/f'graph_{i}'
    out.mkdir(exist_ok=True)
    sha=hashlib.sha256((d/'inputs.npz').read_bytes()).hexdigest()
    small=json.loads((base/f'runs/small_{i:02}_0/fit.json').read_text())
    assert small['version']==version and cfg['em_max']==500
    with np.load(d/'post5000.npz') as ref:
        assert sha==str(ref['sha']) and len(ref['loss'])==5001
    with np.load(d/'inputs.npz') as f:x=f['S']
    assert x.shape==(1000,1000)
    if (out/'fit.json').exists():
        old=json.loads((out/'fit.json').read_text())
        assert old['sha']==sha and old['version']==version
        return
    print('start',i,sha,flush=True)
    t=time.monotonic()
    info,arrays=fit(x,cfg['seed_base']+100+i)
    info.update(graph=i,sha=sha,version=version,seconds=time.monotonic()-t,shape=list(x.shape),numpy=np.__version__)
    assert info['proposals']==small['proposals'] and info['accepted'] and info['uphill']
    np.savez_compressed(out/'scores.npz',**arrays)
    (out/'fit.json').write_text(json.dumps(info,indent=2))
    print('finished',i,info['em_steps'],info['seconds'],flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(10) as pool:pool.map(task,range(10))
    from medium1000_score import summarize
    summarize()
