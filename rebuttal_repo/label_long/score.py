from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'fig4_long'))
from score import rank, ix, np, write, root

rows=[]
summary=[]
for case,name in [('two','ComInf'),('equal','ComInf'),('two','Detected')]:
    values=[]
    for i in range(10):
        src=root/'r1_extra/runs'/f'{case}_1000_1000_{i}'
        with np.load(src/'input.npz') as f:
            y=f['prob'][ix]>0
        with np.load(out/f'{case}_{name}_{i}'/'ComInfLong.npz') as m:
            assert len(m['loss'])==5000 and np.isfinite(m['loss']).all()
            with np.load(src/(name+'.npz')) as old:
                assert np.array_equal(m['mask'],old['mask'])
            a=m['A']
            assert np.isfinite(a).all()
            roc,ap=rank(y,np.maximum(a,a.T)[ix])
            values.append((roc,ap))
            rows.append(dict(case=case,method=name,rep=i,steps=5000,best_step=int(m['chosen']),roc=roc,ap=ap))
    roc,ap=np.mean(values,axis=0)
    rs,aps=np.std(values,axis=0,ddof=1)
    summary.append(dict(case=case,method=name,reps=10,roc=roc,roc_sd=rs,ap=ap,ap_sd=aps))
write('R1_label_long_runs.csv',rows)
write('R1_label_long_summary.csv',summary)
print(summary)
