"""Check input dependence, not reconstruction accuracy. Run from rebuttal_work."""
from pathlib import Path
import sys, os
os.environ['CUDA_VISIBLE_DEVICES']=''
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent/'DNIT/mycode'))
# Scoring is explicitly disabled for this input-only test.
import types, importlib.util
if importlib.util.find_spec('sklearn') is None:
    def unavailable(*args,**kwargs):
        raise RuntimeError("Scoring is disabled")
    metrics=types.ModuleType('sklearn.metrics')
    metrics.roc_auc_score=metrics.average_precision_score=unavailable
    sys.modules['sklearn.metrics']=metrics
import main, model1 as m, numpy as np, networkx as nx
from unittest.mock import patch
m.torch.set_num_threads(1)
data=np.load(base/'section3/runs/small_00_0/inputs.npz')
s=data['S'].astype(float)
c=dict(enumerate(data['C'].astype(int)))
n=len(c)
scores=main.fast_imi_and_prob(s.T)[0]
_,low=main.modified_kmeans_fast_log_partitioned(scores,c)
mask=(scores>max(low.values())).astype(float)
def test(g,a):
    out={}
    def capture_scores(x,truth):
        out['scores']=x.copy()
    def capture_edges(graph,truth):
        out['edges']=nx.to_numpy_array(graph)
    with patch.object(m,'calculate_continuous_auc',capture_scores), patch.object(m,'calculate_F1',capture_edges):
        m.run_torch_version(g,n,s,c,a,.1,mask.copy(),iterations=20)
    return out
x=test(None,None)
y=test(nx.path_graph(n),nx.to_numpy_array(nx.path_graph(n)))
print('N, cascades, mask, predicted edges:',n,len(s),mask.sum(),x['edges'].sum()/2)
assert np.isfinite(x['scores']).all() and x['scores'].max()>0 and x['edges'].sum()>0
for k in x:
    assert np.array_equal(x[k],y[k])
    print(k,'identical, max difference',abs(x[k]-y[k]).max())
