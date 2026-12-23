import csv,itertools,statistics
from pathlib import Path
rows=list(csv.DictReader(open('tables/lfr_runs.csv')))
values={m:[float(r['f1']) for r in rows if r['mode']==m and r['scale']=='small'] for m in ['full','noise','detect']}
out=[]
for m in ['noise','detect']:
    d=[a-b for a,b in zip(values[m],values['full'])]
    assert len(d)==10
    p=sum(abs(sum(x*s for x,s in zip(d,signs)))>=abs(sum(d))-1e-12 for signs in itertools.product([-1,1],repeat=10))/1024
    out.append(dict(contrast=m+' minus full',mean=statistics.mean(d),sd=statistics.stdev(d),p=p))
out.sort(key=lambda x:x['p'])
out[0]['holm']=min(1,2*out[0]['p'])
out[1]['holm']=max(out[0]['holm'],out[1]['p'])
with open('tables/paired.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
