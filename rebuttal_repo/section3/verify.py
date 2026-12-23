import csv, json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
def load(name):
    with (base/'tables'/f'{name}.csv').open() as f:return list(csv.DictReader(f))
runs=load('runs')
assert len(runs)==800
for path in sorted((base/'runs').glob('*_*_*')):
    spread=json.loads((path/'metrics.json').read_text())['spread']
    selected=[r for r in runs if r['scale']==spread['scale'] and int(r['graph'])==spread['graph'] and float(r['ratio'])==spread['ratio']]
    by_method={r['method']:r for r in selected}
    assert len(by_method)==10
    for key1,key2 in [('ComInf','RegGlobal'),('NoRegDual','NoCommunity')]:
        for metric in ['roc','ap']:
            assert by_method[key1][metric]==by_method[key2][metric]
    with np.load(path/'inputs.npz') as f:
        n=len(f['C'])
        idx=np.triu_indices(n,1)
        y=f['prob'][idx]>0
    with np.load(path/'predictions.npz') as outputs:
        for name,row in by_method.items():
            if name in ('TWIND','SIDN'):
                with np.load(path/(name+'.npz')) as b:adj=b['edges']
                assert row['ap']=='NA' and row['roc']=='NA'
            else:adj=outputs[name]
            pred=adj if adj.ndim==1 else (adj|adj.T)[idx]
            cm=np.bincount(2*y.astype(int)+pred.astype(int),minlength=4)
            assert list(cm)==[int(row[q]) for q in ['tn','fp','fn','tp']]
            assert int(row['tp'])+int(row['fn'])==spread['edges']
assert len(load('spread'))==80 and len(load('training'))==400
assert all(r['observed']==r['total'] for r in load('seed'))
assert all(int(r['count'])==10 for r in load('pairs'))
assert all(float(x['max_score_change'])>0 for x in load('diagnostics') if x['control'] in ['Random','Oracle'])
print('PASS: 80 datasets, 800 predictions, 400 stage histories, seed visibility, paired inputs, shared score invariance')
