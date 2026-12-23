from p0 import *
p=repo/'result/supplied_result/results_method/20261015T060855_519125Z/LFR(Small)/cascades100_seed42_run0.npz'
record=json.loads(p.with_suffix('.json').read_text())
settings=record['settings']
params={k:settings[k] for k in ['iterations','seed_iterations','lr','gamma','l1_lambda','patience','tol','w_min','w_max','eps','seed_prior']}
torch.manual_seed(settings['seed'])
with np.load(p) as f:
    x=f['snapshots']
    n=x.shape[1]
    print(p.relative_to(repo),x.shape,params,flush=True)
    m,t=ci.fit_network(n,x,f['community_labels'],prune_network=f['candidate_mask'],**params,device='cpu',verbose=False)
    a=m._get_prob_matrix().detach().numpy()
    idx=np.triu_indices(n,1)
    y=f['true_probabilities'][idx]>0
    print('steps',[len(z)-1 for z in m.history.values()],'runtime',t)
    for name,arr in [('archived',f['A']),('replayed',a)]:
        print(name,rank(y,arr[idx]),metrics(y,arr[idx]>=settings['xi']))
    print('max abs error A',np.max(abs(a-f['A'])),'adjacency disagreements',np.sum((a>=settings['xi'])!=f['adjacency']))
