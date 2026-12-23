from common import *
import json,io
from contextlib import redirect_stdout
from community_threshold_reference import post_processing_with_community

def read(name):
    with open('tables/'+name+'.csv') as f:return list(csv.DictReader(f))
rows=read('sensitivity')
assert len(rows)==120 and len(read('paired'))==11
previous=[r for r in csv.DictReader(open('../section4/tables/lfr_runs.csv')) if r['mode']=='full']
for scale,items in [('small',rows),('medium',read('medium'))]:
    for i in range(10):
        batch=[r for r in items if int(r['rep'])==i and float(r.get('mu',.1))==.1 and float(r.get('gamma',.1))==.1 and float(r.get('lam',.001))==.001]
        assert len(batch)==3 and len(set(r['ap'] for r in batch))==len(set(r['roc'] for r in batch))==1
        a,=[r for r in batch if float(r['beta'])==1.]
        b,=[r for r in previous if r['scale']==scale and int(r['rep'])==i]
        for k in ['ap','f1','precision','recall','tin','tout']:assert np.isclose(float(a[k]),float(b[k]))
for r in rows:
    i,mu=r['rep'],r['mu']
    f=np.load(f'runs/data_{i}_{mu}.npz')
    a=np.load(f"runs/score_{i}_{mu}_{r['gamma']}_{r['lam']}.npz")['A']
    idx=np.triu_indices(100,1)
    with redirect_stdout(io.StringIO()):
        avg,G=post_processing_with_community(a,f['C'],float(r['beta']))
    y=f['prob'][idx]>0
    assert np.isclose(avg,(float(r['tin'])+float(r['tout']))/2)
    pred=nx.to_numpy_array(G)>0
    assert np.array_equal(pred,threshold(a,f['C'],float(r['beta']))[0])
    for k,v in p0.metrics(y,pred[idx]).items():
        if v is not None:assert np.isclose(v,float(r[k]))
print('PASS 120 Small outputs against supplied function, 30 Medium evaluations, all 20 defaults against section 4')
agg=read('error_summary')
for mode in set(x['mode'] for x in agg):
    g={r['kind']:r for r in agg if r['mode']==mode}
    for k in ['fp','eligible','survive']:
        assert sum(int(g[key][k]) for key in ['both','neither','reverse_only','twohop_only'])==int(g['all'][k])
        for key in ['reverse','twohop']:assert int(g[key][k])==int(g[key+'_only'][k])+int(g['both'][k])
assert len(read('errors'))==105 and len(agg)==35
print('PASS 15 directed evaluations with disjoint and overlapping categories')
if '--partial' not in sys.argv:
    import verify_scale
