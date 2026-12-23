"""Mastodon prefixes drawn from each full 2500-cascade simulation."""
import score,train
from train import base,np,save,p0,digest,torch,get_context
original=base/'runs'
out=base/'nested'
def prepare(i,m):
    d=out/f'mast_{i}_{m}_0'
    if m in (500,2500):
        if not d.exists():d.symlink_to(original/d.name,target_is_directory=True)
        return
    d.mkdir(exist_ok=True)
    if (d/'inputs.npz').exists():return
    with np.load(original/f'mast_{i}_2500_0/inputs.npz') as f:
        x,s=f['S'][:m],f['seeds'][:m]
        mask,tau=p0.prune(x)
        save(d/'inputs.npz',S=x,seeds=s,mask=mask,tau=tau,**{k:f[k] for k in ('source_sha','extension_seed','C','prob')})
def work(t):
    prepare(t[1],t[2])
    train.work(t)
if __name__=='__main__':
    out.mkdir(exist_ok=True)
    # train and score both resolve destinations under base/runs.
    out=base/'nested'/'runs'
    out.mkdir(exist_ok=True)
    train.base=score.base=out.parent
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(9) as pool:
        pool.map(work,train.jobs('mast'),chunksize=1)
    score.mast()
    print('verified')
