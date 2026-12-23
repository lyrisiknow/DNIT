from data import *
import subprocess,time
if __name__=='__main__':
    for n in [2500,3000]:
        group=[t for t in jobs() if t[1]==n]
        while not all((folder(t)/'input.npz').exists() for t in group):time.sleep(45)
        print('Training',n,flush=True)
        cmd=f"from train import *;torch.optim.AdamW([nn.Parameter(torch.zeros(1))]);p=get_context('fork').Pool(5);p.map(run,{group!r},chunksize=1);p.close();p.join()"
        subprocess.run([sys.executable,'-Bu','-c',cmd],check=True)
