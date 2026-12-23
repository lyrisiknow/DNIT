from pathlib import Path
import csv,json,re
d=Path(__file__).resolve().parents[1]
log=d.parent/'DNIT/result/result_process.jsonl'
rows={}
for i,l in enumerate(log.read_text().splitlines(),1):
    if not l.strip(): continue
    for key,v in json.loads(l).items():
        mat=re.fullmatch(r'LFR_(\w+)_n(\d+)(?:p(\d+))?(auc|f1)(-?)',key)
        if not mat:continue
        name,n,count,metric,minus=mat.groups()
        group=(name+minus,int(n),int(count or 0))
        row=rows.setdefault(group,dict(method=name+minus,n=n,cascades=count or 'size_sweep',roc='NA',pr='NA',precision='NA',recall='NA',f1='NA',mcc='NA',auc_line='NA',f1_line='NA',flag='no discrete record'))
        if metric=='auc':
            row.update(roc=v[0],pr=v[1],auc_line=i)
        elif isinstance(v,list) and len(v)==3 and all(0<=x<=1 for x in v):
            row.update(precision=v[0],recall=v[1],f1=v[2],f1_line=i,flag='historical only')
        else:row.update(flag='invalid f1 '+str(v),f1_line=i)
with (d/'tables/history.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=next(iter(rows.values())));w.writeheader();w.writerows(rows.values())
for key,row in rows.items():
    if row['method']=='ComInf' and row['roc']!='NA':
        for metric in ['roc','pr']:
            larger=[a['method'] for k,a in rows.items() if k[1:]==key[1:] and a[metric]!='NA' and a[metric]>row[metric]]
            if larger:print(key,metric,larger)
