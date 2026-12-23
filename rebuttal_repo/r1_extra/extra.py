from data import *
import time, subprocess
large=[t for t in jobs() if t[1]>1000]
if __name__=='__main__':
    for n in sorted(set(t[1] for t in large)):
        group=[t for t in large if t[1]==n]
        while not all((folder(t)/'input.npz').exists() for t in group):time.sleep(30)
        print('Scoring baselines',n,flush=True)
        cmd=f"from baselines import *;p=get_context('fork').Pool(3);p.map(run,{group!r},chunksize=1);p.close();p.join()"
        subprocess.run([sys.executable,'-Bu','-c',cmd],check=True)
