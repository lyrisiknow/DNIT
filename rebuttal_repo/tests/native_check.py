from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from p0 import *
with np.load(R/'pilot.npz') as z:
    assert np.array_equal(twind(z['S'],'native'),z['TWIND'])
print('PASS: native kernel matches pilot edge set')
from native import make_score
from itertools import islice
for path in sorted((R/'paired').glob('*.npz')):
    with np.load(path) as z:
        x=z['S']
    raw=functions('baseline/TWIND.py',['fast_score','calculate_mi'])
    fast=make_score(x,[math.lgamma(k+1) for k in range(len(x)+2)])
    for n in [1,2,4,8,15]:
        for target in [0,100,500,999]:
            parents=list(range(1,n+1))
            v=fast(x,target,parents)
            np.testing.assert_allclose(v,raw['fast_score'](x,target,parents),rtol=1e-13)
    print(path.stem,'PASS: 20 score checks for parent counts 1,2,4,8,15')
