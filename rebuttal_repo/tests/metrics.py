"""Hand-checkable fixture only. No paper data or training."""
import numpy as np

def ranking(y, scores):
    pos, neg = scores[y], scores[~y]
    auc = (pos[:,None] > neg).mean() + .5*(pos[:,None] == neg).mean()
    ap = np.mean([y[scores >= t].mean() for t in pos])
    return auc,ap

truth=np.array([[0,1,0],[0,0,0],[1,0,0]],dtype=bool)
scores=np.array([[0,.9,.8],[.1,0,.2],[.7,.3,0]])
mask=~np.eye(3,dtype=bool)
upper=np.triu_indices(3,1)
assert truth[mask].sum()==2 and truth[upper].sum()==1
expected=(7/8,5/6)
for threshold in (.65,.85):
    pred=scores>=threshold
    result=ranking(truth[mask],scores[mask])
    np.testing.assert_allclose(result,expected)
    f1=2*(pred & truth).sum()/(pred.sum()+truth.sum())
    np.testing.assert_allclose(f1,.8 if threshold==.65 else 2/3)
    print('fixture only',threshold,'ROC/AP',*result,'F1',f1)
assert ranking(truth[upper],scores[upper])==(1,1)
assert ranking(truth[mask],scores.T[mask])!=ranking(truth[mask],scores[mask])
print('PASS: orientation, upper triangle, fixed scores and threshold')
