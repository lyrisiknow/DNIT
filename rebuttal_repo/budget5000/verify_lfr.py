from pathlib import Path
import sys,os,csv,hashlib
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'dec18'))
from train import np,torch,ci,digest
sys.path.insert(0,str(root/'fig4_long'))
from score import rank,ix,write
for m in (1000,2500):
 rows=[]
 for i in range(10):
    d=root/f'dec18/runs/lfr_{i}_{m}_0'
    sha=digest(d/'inputs.npz')
    with np.load(d/'inputs.npz') as f:
        c,p,x,mask=[f[k] for k in ('C','prob','S','mask')]
    y=p[ix]>0
    row=dict(m=m,i=i,sha=sha)
    for name,tag in [('long','post5000'),('random','random5000')]:
        if m==2500:
            state=torch.load(root/f'dec18/snapshots5000/{d.name}_{name}.pt',map_location='cpu',weights_only=True)
            assert state['sha']==sha and len(state['hist'])==5001 and min(state['hist'])==state['best']
            with np.load(d/(name+'.npz')) as f:
                assert str(f['sha'])==sha
                np.testing.assert_array_equal(state['hist'],f['loss'][:5001])
                if name=='random':np.testing.assert_array_equal(f['chosen'],(np.random.default_rng(41000+i).random(x.shape)*x).argmax(1))
            model=ci.LatentSeedInferenceIC(len(c),x,c,.1,.001,mask)
            model.A_param.data.copy_(state['theta'])
            a=model._get_prob_matrix().detach().numpy()
        else:
            if not (d/(tag+'.npz')).exists():continue
            with np.load(d/(tag+'.npz')) as f:
                assert str(f['sha'])==sha and len(f['loss'])==5001
                a=f['A']
        assert np.isfinite(a).all() and not a[~mask].any()
        row[tag+'_roc'],row[tag+'_ap']=rank(y,np.maximum(a,a.T)[ix])
    rows.append(row)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 for k in keys[3:]:
    vs=[r[k] for r in rows if k in r]
    print(m,k,len(vs),np.mean(vs),np.std(vs,ddof=1),flush=True)
 write('R3_5000_check_'+str(m)+'.csv',[{k:r.get(k,'') for k in keys} for r in rows])
