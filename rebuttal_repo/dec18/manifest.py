"""Audit the seven groups by input and output path, including recovered checkpoints."""
from pathlib import Path
import csv,json,numpy as np
root=Path(__file__).resolve().parents[1]
runs=root/'dec18/runs'
q=root/'budget5000/runs'
rows=[]
def add(group,p,k='loss',offset=1,phase1=None):
    with np.load(p) as f:
        loss=f[k]
        assert len(loss)==5000+offset and np.isfinite(loss).all(),p
        chosen=int(f['chosen']) if not offset else int(np.argmin(loss))
        assert 0<=chosen<=5000
        a=f['A']
        assert a.shape==(1000,1000) and np.isfinite(a).all()
        if phase1:
            with np.load(phase1) as s:
                assert len(s['loss'])==501 and np.isfinite(s['loss']).all()
                if phase1!=p:assert str(s['sha'])==str(f['sha'])
    rows.append([group,str(p.relative_to(root)),500 if phase1 else '',len(loss)-offset,chosen])
for case,name in [('two','ComInf'),('two','Detected'),('equal','ComInf')]:
    for i in range(10):
        p=root/f'label_long/{case}_{name}_{i}/ComInfLong.npz'
        add('labels',p,offset=0)
        with np.load(p) as a,np.load(root/f'r1_extra/runs/{case}_1000_1000_{i}/{name}.npz') as b:
            np.testing.assert_array_equal(a['mask'],b['mask'])
            if 'loss' in b:np.testing.assert_allclose(a['loss'][:100],b['loss'])
for m in (500,1000,1500,2000,2500):
    for i in range(10):
        if i<5 or m==1500:add('figure4',q/f'code_1000_{m}_{i}/ComInfLong.npz',offset=0)
        for r in range(4 if m==1000 else 1):
            d=runs/f'lfr_{i}_{m}_{r}'
            add('ratios' if m==1000 else 'posterior',d/'post5000.npz',phase1=d/'stage1.npz')
            if r==0:add('random',d/'random5000.npz',phase1=d/'stage1.npz')
for p in q.glob('*/result.npz'):add('noise',p,k='loss2',phase1=p)
p=runs/'scale_1000/result.json'
r=json.loads(p.read_text())
assert (r['steps1'],r['steps2'],r['n'],r['cascades'])==(500,5000,1000,1000)
with np.load(p.parent/'history.npz') as f:
    assert len(f['stage2'])==5001
    rows.append(['scale',str(p.relative_to(root)),500,5000,int(np.argmin(f['stage2']))])
from collections import Counter
print(Counter(r[0] for r in rows))
assert len(set(r[1] for r in rows))==len(rows)==194
with open(root/'tables/ComInf_5000_manifest.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['group','result','stage1','steps','selected_step'])
    w.writerows(rows)
