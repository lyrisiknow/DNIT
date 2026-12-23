from common import *
import time,resource,json,platform,gc
n=int(sys.argv[1])
torch.set_num_threads(8)
torch.manual_seed(21021)
if n<=3000:
    f=np.load(f'../section4/runs/lfr_{n}.npz')
    c,e=f['C'],f['A']
else:c,e=graph(n,0,.1)
s,p=simulate(c,e,0,500)
del p,e
gc.collect()
clock=time.perf_counter
t0=clock()
mask,tau=p0.prune(s)
t1=clock()
print('pruned',n,t1-t0,flush=True)
model=ci.LatentSeedInferenceIC(n,s,c,.1,.001,mask)
ci._optimize_stage(model,50,.01,100,1e-5,'stage1',False)
model.freeze_seeds_and_compute_ipw()
t2=clock()
print('stage1',t2-t1,flush=True)
ci._optimize_stage(model,100,.01,100,1e-5,'stage2',False)
t3=clock()
print('stage2',t3-t2,flush=True)
with torch.no_grad():a=model._get_prob_matrix().numpy()
pred,ts=threshold(a,c)
t4=clock()
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
assert np.isfinite(a).all() and not pred.diagonal().any()
row=dict(n=n,cascades=len(s),groups=len(set(c)),active=float(s.mean()),candidates=int(mask.sum()),steps1=len(model.history['stage1'])-1,steps2=len(model.history['stage2'])-1,prune=t1-t0,stage1=t2-t1,stage2=t3-t2,train=t3-t1,inference=t4-t3,total=t4-t0,peak_MiB=peak,edges=int(pred.sum()//2),threads=torch.get_num_threads(),device='cpu',torch=torch.__version__,numpy=np.__version__,networkx=nx.__version__,python=platform.python_version())
print(row)
Path(f'runs/scale_{n}.json').write_text(json.dumps(row))
