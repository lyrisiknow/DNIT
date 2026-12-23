import os,sys,hashlib,time,json
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from model import fit,cfg,np
base=Path(__file__).resolve().parent
def run(scale,i):
    name=f'{scale}_{i:02}_0'
    out=base/'runs'/name
    out.mkdir(exist_ok=True)
    inp=base.parent/'section3/runs'/name/'inputs.npz'
    sha=hashlib.sha256(inp.read_bytes()).hexdigest()
    version=hashlib.sha256((base/'config.json').read_bytes()+(base/'model.py').read_bytes()).hexdigest()
    if (out/'fit.json').exists():
        old=json.loads((out/'fit.json').read_text())
        assert old['sha']==sha and old['version']==version
        return
    s=np.load(inp)['S']
    t=time.monotonic()
    info,arrays=fit(s,cfg['seed_base']+i+(100 if scale=='medium' else 0))
    info.update(name=name,sha=sha,version=version,seconds=time.monotonic()-t,
                shape=list(s.shape),numpy=np.__version__)
    print(info,flush=True)
    assert info['proposals'] and info['accepted'] and info['uphill']
    np.savez_compressed(out/'scores.npz',**arrays)
    (out/'fit.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
