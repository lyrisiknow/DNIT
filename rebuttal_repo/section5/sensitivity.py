from common import *
from community_threshold_reference import post_processing_with_community
from contextlib import redirect_stdout
import io
from multiprocessing import get_context

def sweep(i):
    torch.manual_seed(21021+i)
    rows=[]
    for mu in [.1,.05,.2,.3]:
        c,e=graph(100,i,mu)
        s,p=simulate(c,e,i,100)
        mask,_=p0.prune(s)
        ix=np.triu_indices(len(c),1)
        y=e[ix]
        within=e&(c[:,None]==c)
        across=e&~within
        if mu==.1:
            f=np.load(f'../section3/runs/small_{i:02}_0/inputs.npz')
            assert all(np.array_equal(f[k],v) for k,v in [('S',s),('C',c),('mask',mask)]) and np.allclose(f['prob'],p)
        np.savez_compressed(f'runs/data_{i}_{mu}.npz',S=s,C=c,prob=p,mask=mask)
        initial=ci.LatentSeedInferenceIC(100,s,c,.1,.001,mask)
        ci._optimize_stage(initial,50,.01,100,1e-5,'stage1',False)
        params=[(.1,.001)]
        if mu==.1:params+=[(g,.001) for g in (0,.01,1)]+[(.1,l) for l in (0,.0001,.01)]
        for g,l in params:
            model=ci.LatentSeedInferenceIC(100,s,c,g,l,mask)
            model.A_param.data.copy_(initial.A_param.detach())
            model.freeze_seeds_and_compute_ipw()
            ci._optimize_stage(model,100,.01,100,1e-5,'stage2',False)
            a=model._get_prob_matrix().detach().numpy()
            assert np.isfinite(a).all() and not a[~mask].any()
            np.savez_compressed(f'runs/score_{i}_{mu}_{g}_{l}.npz',A=a)
            roc,ap=p0.rank(y,np.maximum(a,a.T)[ix])
            original=(mu,g,l)==(.1,.1,.001)
            if original:
                assert np.allclose(a,np.load(f'../section4/runs/small_{i}_full.npz')['A'])
            for beta in ([1.,.5,2.] if original else [1.]):
                pred,ts=threshold(a,c,beta)
                if i==0 or original:
                    with redirect_stdout(io.StringIO()):
                        avg,G=post_processing_with_community(a,c,beta)
                    assert avg==sum(ts)/2 and np.array_equal(nx.to_numpy_array(G)>0,pred)
                rows.append(dict(rep=i,mu=mu,gamma=g,lam=l,beta=beta,groups=len(set(c)),cross=across.sum()/e.sum(),p_in=p[within].mean(),p_out=p[across].mean(),activation=s.mean(),tin=ts[0],tout=ts[1],ap=ap,roc=roc,**p0.metrics(y,pred[ix])))
    print('checked',i,flush=True)
    return rows
if __name__=='__main__':
    torch.set_num_threads(1)
    with get_context('fork').Pool(4) as pool:results=pool.map(sweep,range(10))
    save('sensitivity',[r for group in results for r in group])
