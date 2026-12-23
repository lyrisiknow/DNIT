from train import *
if __name__=='__main__':
    jobs0=[t for t in list(jobs())[:30] if not (folder(t)/'ComInf.npz').exists()]
    print(jobs0,flush=True)
    with get_context('fork').Pool(3) as pool:pool.map(run,jobs0,chunksize=1)
