from train import *
if __name__=='__main__':
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    ms=list(map(int,sys.argv[2:]))
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        pool.map(work,[t for t in jobs('seeds') if t[2] in ms],chunksize=1)
