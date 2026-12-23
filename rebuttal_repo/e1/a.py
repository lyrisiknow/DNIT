import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'r1_extra'))
from longrun import *
if __name__=='__main__':
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(5) as pool:pool.map(run_long,[('code',1000,1500,i) for i in range(5,10)])
