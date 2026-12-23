from empirical import *
import time
def calc(t):
    d=folder(t)
    while not (d/'ComInf.npz').exists():time.sleep(30)
    variants.run(t)
    score.work(t)
if __name__=='__main__':
    train.torch.optim.AdamW([train.nn.Parameter(train.torch.zeros(1))])
    with get_context('fork').Pool(3) as pool:pool.map(calc,list(datasets()),chunksize=1)
