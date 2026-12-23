from stats23 import *
rows=read(base/'tables/E2_metrics.csv')
missing=[]
for r in rows:
    if r['batch']!='A' or r['method']!='ComInf' or r['case']=='equal' or r['case']=='two' and r['m']=='1000':continue
    for k,reason in [('DNIT','未保存原版连续矩阵。逐级联全量 logdet 未补训，DNIT_sample 单列'),('PIND','未保存原版连续矩阵。原版依赖 SciPy 与 sklearn，PIND_proj 单列'),('K-Lifts','原始前 K 边集只定义无向边，不能当作有向预测')]:
        if k=='K-Lifts' and r['domain']!='directed':continue
        missing.append(dict(**{x:r[x] for x in fields},method=k,status='未取得',reason=reason))
write('E2_missing',missing)
