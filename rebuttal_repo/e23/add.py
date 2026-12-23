from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'r1_extra'))
import data,train,baselines,variants
from data import np,get_context
for module in [data,train,baselines,variants]:
    module.folder=lambda t:here/'runs'/('_'.join(map(str,t)))
def one(i):
    t=('two',1000,1500,i)
    data.simulate(t)
    train.run(t)
    baselines.run(t)
    variants.run(t)
if __name__=='__main__':
    train.torch.optim.AdamW([train.nn.Parameter(train.torch.zeros(1))])
    with get_context('fork').Pool(2) as pool:pool.map(one,range(10),chunksize=1)
