from pathlib import Path
import csv,json
import numpy as np
base=Path(__file__).resolve().parent
rows=[]
for i in range(10):
    folder=base/'runs'/f'small_{i:02}_0'
    original=json.loads((folder/'metrics.json').read_text())['rows'][0]
    new=json.loads((folder/'budget.json').read_text())
    row=dict(graph=i,stage1=new['steps'][0],stage2=new['steps'][1],seconds=new['seconds'])
    for k in ['precision','recall','f1','mcc','roc','ap']:
        row[k+'_short']=original[k]
        row[k+'_long']=new[k]
        row[k+'_delta']=new[k]-original[k]
    rows.append(row)
with (base/'tables/budget.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
for key in ['f1','roc','ap']:
    diff=np.array([r[key+'_delta'] for r in rows])
    ci=np.quantile(np.random.default_rng(719).choice(diff,(20000,10)).mean(1),[.025,.975])
    print(key,*[np.mean([r[key+'_'+s] for r in rows]) for s in ['short','long']],diff.mean(),ci,(diff>0).sum())
