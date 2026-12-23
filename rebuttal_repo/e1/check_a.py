from pathlib import Path
import sys,tempfile,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'r1_extra'))
import data
from train import np,prune
original=data.folder
with tempfile.TemporaryDirectory() as tmp:
    data.folder=lambda t: Path(tmp)/original(t).name
    for i in range(10):
        t=('code',1000,1500,i)
        d=original(t)
        data.simulate(t)
        with np.load(d/'input.npz') as f,np.load(data.folder(t)/'input.npz') as replica:
            for key in replica.files:np.testing.assert_array_equal(f[key],replica[key])
            mask=prune(f['S'].astype(float),f['C'])
        with np.load(d/'ComInf.npz') as p:
            np.testing.assert_array_equal(p['mask'],mask)
        print(i,hashlib.sha256((d/'input.npz').read_bytes()).hexdigest(),flush=True)
