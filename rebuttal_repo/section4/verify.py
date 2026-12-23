from pathlib import Path
import csv,numpy as np
def read(k):
    with open('tables/'+k+'.csv') as f:return list(csv.DictReader(f))
assert len(read('archives'))==8 and all(r['partition']==r['adjacency']=='True' for r in read('archives'))
for r in read('lfr'):
    a=np.load('runs/lfr_'+r['n']+'.npz')
    assert sorted(np.unique(a['C'],return_counts=True)[1])==list(map(int,r['sizes'].split()))
    assert a['A'].sum()==2*int(r['edges_clean'])
assert len(read('lfr'))==10
inst=read('instances')
assert len(inst)==10 and sum(int(r['inside'])+int(r['outside']) for r in inst)==27308
assert sum(int(r['users']) for r in inst)==1340
data=read('mast_runs')
assert len(data)==15 and len(read('lfr_runs'))==40
for r in data:
    i=r['rep']
    src=np.load('runs/mast_'+i+'.npz')
    x=src['S'].copy()
    assert x.shape==(500,1340) and x[np.arange(500),src['seeds']].all()
    mode=r['mode']
    if mode=='instance':x[:,src['C']==int(i)]=0
    elif mode!='full':
        order=np.random.default_rng(8400+int(i)).permutation(np.flatnonzero(x))
        x.flat[order[:round(len(order)*int(mode[4:])/100)]]=0
    assert int(r['hidden'])==src['S'].sum()-x.sum()
    assert int(r['seed_hidden'])==500-x[np.arange(500),src['seeds']].sum()
    assert int(r['empty'])==500-x.any(1).sum()
    assert np.array_equal(x[x.any(1)],np.load('runs/mast_'+i+'_'+mode+'.npz')['X'])
rows=read('mast_scores')+read('lfr_scores')
assert len(rows)==330
for j in range(0,len(rows),3):
    a,b,c=rows[j:j+3]
    n={'small':100,'medium':1000,'mast':1340}[a['scale']]
    assert int(a['pairs'])==n*(n-1)
    for k in ['pairs','positives','tp','fp','tn','fn']:
        assert int(a[k])==int(b[k])+int(c[k])
    for r in [a,b,c]:
        for k in ['ap','recall','f1','rate']:assert 0<=float(r[k])<=1
        assert int(r['positives'])==int(r['tp'])+int(r['fn'])
        if r['method']=='ComInf':assert float(r['rmse_edges'])>=float(r['mae_edges'])
for r in read('probability'):
    if r['method']=='ComInf':
        q,=[s for s in rows if s['mode']=='full' and all(s[k]==r[k] for k in ['method','scale','rep','scope'])]
        for k in ['mae_edges','rmse_edges','mae_pairs','rmse_pairs']:assert np.isclose(float(q[k]),float(r[k]))
print('PASS 10 LFR graphs, 8 matching archives, 10 instances, 40 LFR evaluations, 15 visibility conditions, 330 metric rows')
