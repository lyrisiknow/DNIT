"""Pair the Figure 4 supplementary runs by batch and verify input identity."""
import csv
from pathlib import Path
from hashlib import sha256
import numpy as np

root = Path(__file__).resolve().parents[1]
tables = root / 'tables'

def read(name):
    with (tables / name).open() as f:
        return list(csv.DictReader(f))

def write(name, rows):
    with (tables / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

tw = {}
for row in read('E2_runs.csv'):
    if (row['batch'],row['case'],row['n'],row['method'],row['domain']) != ('A','code','1000','TWIND','union'):
        continue
    key = int(row['m']), int(row['rep'])
    assert key not in tw and row['kind']=='gain'
    tw[key] = row
paired = []
for row in read('R1_fig4_long_runs.csv'):
    b, i = int(row['beta']), int(row['rep'])
    t = tw[b,i]
    assert row['folder']==t['folder'] and row['seed']==t['diffusion']
    assert row['input_sha256']==t['sha']==sha256((root/row['folder']/'input.npz').read_bytes()).hexdigest()
    import sys
    sys.path.insert(0,str(root/"fig4_long"))
    from score import ap,ix
    with np.load(root/'budget5000/runs'/Path(row['folder']).name/'ComInfLong.npz') as f, np.load(root/row['folder']/'input.npz') as inputs, np.load(root/row['folder']/'ComInf.npz') as short:
        assert len(f['loss'])==5000 and np.isfinite(f['loss']).all()
        np.testing.assert_array_equal(short['mask'],f['mask'])
        np.testing.assert_allclose(short['loss'],f['loss'][:100])
        row['AP_long']=ap(f['A'],f['mask'],inputs['prob'][ix]>0)
    paired.append(dict(beta=b,rep=i,sha=t['sha'],short=float(row['AP_short']),cominf=float(row['AP_long']),twind=float(t['ap']),delta=float(row['AP_long'])-float(t['ap'])))
summary = []
for b,n in [(500,5),(1000,5),(1500,5),(2000,5),(2500,5),(1500,10)]:
    group = sorted((r for r in paired if r['beta']==b and r['rep']<n),key=lambda r:r['rep'])
    assert [r['rep'] for r in group]==list(range(n)) and len({r['sha'] for r in group})==n
    for k in (['cominf','short'] if n==10 else ['cominf']):
        a,t = [np.array([r[j] for r in group]) for j in (k,'twind')]
        d = a-t
        lo,hi = np.quantile(np.random.default_rng(719).choice(d,(20000,n)).mean(1),[.025,.975])
        summary.append(dict(beta=b,n=n,steps=5000 if k=='cominf' else 100,cominf=a.mean(),cominf_sd=a.std(ddof=1),twind=t.mean(),twind_sd=t.std(ddof=1),delta=d.mean(),low=lo,high=hi,wins=int((d>0).sum())))
        print(b,n,k,*(f'{x:.5f}' for x in [a.mean(),a.std(ddof=1),t.mean(),t.std(ddof=1),d.mean(),lo,hi]),int((d>0).sum()))
write('R1_twind_5000_runs.csv',paired)
write('R1_twind_5000_summary.csv',summary)
