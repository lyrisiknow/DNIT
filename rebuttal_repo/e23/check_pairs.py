import tempfile,sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'r1_extra'))
import data
from data import np
original=data.folder
with tempfile.TemporaryDirectory() as tmp:
    data.folder=lambda t:Path(tmp)/original(t).name
    for i in range(10):
        for case in ('two','equal'):
            t=case,1000,1000,i
            data.simulate(t)
            with np.load(original(t)/'input.npz') as f,np.load(data.folder(t)/'input.npz') as g:
                for key in g.files:np.testing.assert_array_equal(f[key],g[key])
            print(case,i,'verified')
