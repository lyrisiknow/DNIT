from run import base,p0,ci,np,torch,time,json,sys
i=int(sys.argv[1])
folder=base/'runs'/f'small_{i:02}_0'
dest=folder/'budget.json'
if dest.exists():sys.exit(0)
with np.load(folder/'inputs.npz') as f:
    x,c,mask,prob=[f[k] for k in ['S','C','mask','prob']]
torch.manual_seed(21021+i)
model,elapsed=ci.fit_network(len(c),x,c,.1,mask,seed_iterations=500,iterations=10000,
                             lr=.01,l1_lambda=.001,device='cpu',verbose=False)
a=model._get_prob_matrix().detach().numpy()
edges,t=p0.cut(a,mask,c)
idx=np.triu_indices(len(c),1)
y=prob[idx]>0
roc,ap=p0.rank(y,np.maximum(a,a.T)[idx])
np.savez_compressed(folder/'budget.npz',A=a,rho=model.seed_responsibilities.numpy(),edges=edges)
out=dict(graph=i,steps=[len(z)-1 for z in model.history.values()],seconds=elapsed,roc=roc,ap=ap,**p0.metrics(y,(edges|edges.T)[idx]))
dest.write_text(json.dumps(out))
print(out)
