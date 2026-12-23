from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p0 import *
from unittest.mock import patch
import types
# Exercise original selection and dispatch with an explicit, independent metric adapter.
adapter=types.ModuleType('sklearn.metrics')
adapter.roc_auc_score=lambda y,s:rank(y,s)[0]
adapter.average_precision_score=lambda y,s:rank(y,s)[1]
y=np.array([[0,1,0],[0,0,0],[1,0,0]],bool)
s=np.array([[1,.9,.8],[.1,1,.2],[.7,.3,1]])
g=nx.from_numpy_array(y,create_using=nx.DiGraph)
with patch.dict(sys.modules,{'sklearn.metrics':adapter}):
    for t,f in [(.65,.8),(.85,.667)]:
        auc,discrete=ci._evaluate(s,s>=t,g)
        assert auc==(.875,.8333) and discrete[2]==f
        print('directed (NumPy backend)',t,auc,discrete)
    assert ci._evaluate(s.T,s.T>=.65,g)[0]!=auc
    assert ci._evaluate(s,s>=.65,g.to_undirected())[0]!=auc
assert rank(np.array([1,0,1,0],bool),np.ones(4))==(.5,.5)
assert rank(np.zeros(4,bool),np.ones(4))==(None,None)
# Distinguish score imbalance from its absolute value.
for t,balance in [(.5,.1),(.9,-.9)]:
    a=np.array([.1,.8])
    v=(1-a[a>=t]).sum()-a[a<t].sum()
    assert np.isclose(v,balance)
    print('threshold, signed, absolute',t,v,abs(v))
X=np.array([[1,1,0],[1,0,1],[0,1,1],[1,0,0]],float)
P=np.array([[0,1,1],[0,0,1],[1,0,0]])
M=ci.LatentSeedInferenceIC(3,X,[0,0,1],.1,.001,P)
with torch.no_grad():
    M.A_param[0,1]=.9
    M.freeze_seeds_and_compute_ipw()
    W=M._get_weights().numpy()
    h=X@W
    assert h[-1,1]>0 and h[-1,0]==0
    losses=(1-X)*h-X*np.log(-np.expm1(-h)+1e-8)
    rho=M.seed_responsibilities.numpy()
    expected=X*np.exp(losses)
    np.testing.assert_allclose(rho,expected/expected.sum(1,keepdims=True),atol=1e-6)
    f=((1-rho)*X).sum(0)/((1-rho).sum(0)+1e-8)
    inv=1/(f+1e-8)
    weight=(1-rho)*np.clip(inv/inv.mean(),.1,10)
    A=-np.expm1(-W)
    avg=np.vstack([A[:2].mean(0),A[:2].mean(0),A[2]])
    total=(weight*losses).sum()/weight.sum()+.1*((A-avg)**2).mean()+.001*(W*np.outer(f,f)).mean()
    np.testing.assert_allclose(M().item(),total,rtol=1e-5)
    assert (A[P==0]==0).all()
    old=M().item()
    M.seed_responsibilities.copy_(torch.tensor(X/X.sum(1,keepdims=True)))
    assert abs(old-M().item())>1e-5
    print('Stage II code, manual, swapped soft exclusions with frozen weights',old,total,M().item())
    try: M.update_seed_responsibilities()
    except RuntimeError: pass
    else: raise AssertionError
for seed in range(3):
    x=np.random.default_rng(seed).integers(2,size=(32,12),dtype=np.uint8)
    assert np.array_equal(twind(x),twind(x,False))
print('PASS')
# Validate the grid search with direct sums, including a missing outer domain.
for groups in [np.array([0,0,1]),np.zeros(3,int)]:
    from p0 import cut
    use=~np.eye(3,dtype=bool)
    edges,ts=cut(s,use,groups)
    same=groups[:,None]==groups[None,:]
    ratio=np.clip(s[use&same].mean()/(s[use&~same].mean()+1e-9),1,5) if (use&~same).any() else 1
    for dom,coef,t in zip([use&same,use&~same],[ratio,1],ts):
        if not dom.any():
            assert t is None
            continue
        vals=s[dom]
        grid=np.linspace(1e-6,.9,2000)
        obj=lambda v:abs((1-vals[vals>=v]).sum()-coef*vals[vals<v].sum())
        assert np.isclose(obj(t),min(map(obj,grid)))
        assert np.array_equal(edges[dom],vals>=t)
print('PASS: absolute threshold grid')
