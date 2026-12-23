"""Replay the 1k scale job solely to recover the best-step indices and check predictions."""
import sys,os
from pathlib import Path
here=Path(__file__).resolve().parent
source=here.parent/'section5'
sys.path.insert(0,str(source))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='8'
from common import *
torch.set_num_threads(8)
torch.manual_seed(21021)
d=here/'runs/scale_1000'
with np.load(d/'scores.npz') as f:
    s,c,mask,a=[f[k] for k in ('S','C','mask','A')]
np.testing.assert_array_equal(mask,p0.prune(s)[0])
model=ci.LatentSeedInferenceIC(1000,s,c,.1,.001,mask)
ci._optimize_stage(model,500,.01,100,1e-5,'stage1',False)
model.freeze_seeds_and_compute_ipw()
ci._optimize_stage(model,5000,.01,100,1e-5,'stage2',False)
pred=model._get_prob_matrix().detach().numpy()
print('max absolute difference',np.abs(pred-a).max())
np.testing.assert_array_equal(pred,a)
np.savez_compressed(d/'history.npz',**model.history)
print([np.argmin(t) for t in model.history.values()])
