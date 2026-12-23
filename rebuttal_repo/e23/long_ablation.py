from measure import *
from stats23 import diff,holm,metrics
import collections
groups=collections.defaultdict(dict)
for d in sorted((base/'e1/runs').glob('medium_*_0')):
    i=int(d.name.split('_')[1])
    src=base/'section3/runs'/d.name
    f=np.load(src/'inputs.npz')
    meta=common(src,f,'medium',i,2,'B')
    meta['folder']=str(d.relative_to(base))
    for key,dual,single in [('ComInf','ComInf','RegGlobal'),('NoReg','NoRegDual','NoCommunity')]:
        g=np.load(d/(key+'.npz'))
        a=g['A']
        assert str(g['sha256'])==meta['sha']
        for method,h,rule in [(dual,threshold(a,f['C'])[0],'dual'),(single,global_edges(a),'global')]:
            groups[method][i]=record(meta,method,f['prob'],a,h,rule,len(g['loss'])-1)
        for k in ('roc','ap'):assert groups[dual][i][k]==groups[single][i][k]
assert all(len(g)==10 for g in groups.values())
write('E3_5_long_runs',[x for g in groups.values() for x in g.values()])
rows=[]
for a,b in [('ComInf','RegGlobal'),('NoRegDual','NoCommunity'),('ComInf','NoRegDual'),('RegGlobal','NoCommunity')]:
    for k in metrics[2:]:
        rows.append(diff(groups[a],groups[b],k,'E3.5/medium_long',a,b))
holm(rows)
write('E3_5_long',rows)
