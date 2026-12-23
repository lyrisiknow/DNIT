from pathlib import Path
import sys,os
base=Path(__file__).resolve().parent
root=base.parent
mode=sys.argv[1]
sys.path.insert(0,str(root/('r1_extra' if mode=='fig4' else 'dec18')))
if mode=='fig4':
    from longrun import run_long,torch,get_context
    jobs=[('code',1000,m,i) for m in (1500,1000,500,2000,2500) for i in range(10 if m==1500 else 5)]
    def work(t):run_long(t,5000,base/'runs')
else:
    from train import job,torch,get_context,ci,np,optimize,digest,save
    jobs=[(m,i,r) for m in (1000,1500,500,2000,2500) for r in (range(4) if m==1000 else [0]) for i in range(10)]
    if mode=='noise':jobs=['false/ratio0_0','false/ratio2_0.3','missing/ratio2_0.3']
    else:assert mode=='lfr'
    def work(t):
        if mode=='lfr':
            m,i,r=t
            job(('lfr',i,m,r,'post5000'))
            if r==0:job(('lfr',i,m,r,'random5000'))
            return
        src=root.parent/'DNIT/result/supplied_result/results_label/20261015T063447_474671Z/LFR(Medium)/cascades1000_run0_repeat0'
        d=base/'runs'/t.replace('/','_')
        d.mkdir(exist_ok=True)
        if (d/'result.npz').exists():return
        f=src/t/'inference.npz'
        sha=digest(f)+digest(src/'data.npz')
        with np.load(src/'data.npz') as data,np.load(f) as old:
            x=data['snapshots']
            c=[int(v) if known else None for v,known in zip(old['observed_labels'],old['label_known'])]
            mask=old['candidate_mask'].astype(bool)
            y=data['true_adjacency']
        model=ci.LatentSeedInferenceIC(1000,x,c,.1,.001,mask)
        h=optimize(model,'stage1',500,d,sha)
        model.freeze_seeds_and_compute_ipw()
        h2=optimize(model,'post5000',5000,d,sha)
        a=model._get_prob_matrix().detach().numpy()
        save(d/'result.npz',A=a,truth=y,sha=sha,loss=h,loss2=h2)
if __name__=='__main__':
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
    print(mode,len(jobs),flush=True)
    with get_context('fork').Pool(min(len(jobs),int(sys.argv[2]))) as pool:
        pool.map(work,jobs,chunksize=1)
