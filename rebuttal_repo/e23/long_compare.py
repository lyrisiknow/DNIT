"""Compare E1 results with fixed baselines. Never mix short and long training."""
from stats23 import *
runs=load()
out=[]
for scale in ('small','medium'):
    data=read(base/'tables'/('E1_small.csv' if scale=='small' else 'E1_medium_full.csv'))
    for ratio in ([2] if scale=='small' else [2,1]):
        for method in (['MI','MICommunity'] if ratio==2 else ['MI','MICommunity','TWIND','SIDN']):
            ref={r['rep']:r for r in runs if r['case']==scale and r['ratio']==ratio and r['method']==method}
            for budget in ['short','long']:
                lhs={}
                for r in data:
                    if int(r['ratio'])!=ratio or r['method']!='ComInf':continue
                    i=int(r['graph'])
                    assert ref[i]['sha']==r['sha256']
                    lhs[i]={**ref[i],**{k:float(r[k+'_'+budget]) for k in metrics[:3]}}
                assert len(lhs)==len(ref)==10
                for k in metrics[:3]:
                    out.append(dict(scale=scale,ratio=ratio,budget=budget,**diff(lhs,ref,k,f'budget/{scale}/{ratio}','ComInf',method)))
holm(out)
write('E3_budget',out)
