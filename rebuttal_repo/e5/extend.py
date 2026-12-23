"""Check EM stopping sensitivity, preserving the original random draws and v1 scores."""
from run import base,np,cfg,hashlib,json,sys,time
import model
def extend(name):
    src=base/'runs'/name
    dst=base/'extended'/name
    dst.mkdir(exist_ok=True,parents=True)
    old=json.loads((src/'fit.json').read_text())
    inp=base.parent/'section3/runs'/name/'inputs.npz'
    assert old['sha']==hashlib.sha256(inp.read_bytes()).hexdigest()
    assert old['version']==hashlib.sha256((base/'config.json').read_bytes()+(base/'model.py').read_bytes()).hexdigest()
    cfg['em_max']=5000
    before=time.monotonic()
    info,arrays=model.fit(np.load(inp)['S'],old['seed'])
    with np.load(src/'scores.npz') as f:
        np.testing.assert_array_equal(f['mask'],arrays['mask'])
        np.testing.assert_allclose(f['residuals'],arrays['residuals'][:old['em_steps']],rtol=1e-8,atol=1e-12)
    info.update(name=name,sha=old['sha'],version=old['version'],seconds=time.monotonic()-before,
                shape=old['shape'],numpy=np.__version__,em_max=cfg['em_max'])
    print(info,flush=True)
    np.savez_compressed(dst/'scores.npz',**arrays)
    (dst/'fit.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':extend(sys.argv[1])
