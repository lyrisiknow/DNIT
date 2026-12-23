from stats23 import *
groups=collections.defaultdict(dict)
for r in load():
    if r['case']=='code' and r['n']==1000 and r['m']==1500:groups[r['method']][r['rep']]=r
rows=[]
for method in ('TWIND','SIDN','TENDS','K-Lifts','PIND_proj','DNIT_sample'):
    for k in metrics[:3]:
        rows.append(diff(groups['ComInfLong'],groups[method],k,'A_long','ComInfLong',method))
holm(rows)
write('E2_long',rows)
