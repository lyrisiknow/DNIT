from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r1_extra'))
from longrun import run_long,torch,nn,get_context

if __name__=='__main__':
    tasks=[('code',1000,b,i) for b in (500,1000,2000,2500) for i in range(5)]
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(20) as pool:
        pool.map(run_long,tasks,chunksize=1)
