from common import *
d=Path('../section4/runs')
c=np.load(d/'mast_0.npz')['C']
e=np.load(d/'mast_0.npz')['prob']>0
neg=~e&~np.eye(len(c),dtype=bool)
reverse=e.T&neg
two=np.zeros_like(e)
for j in range(len(e)):
    two[j]=np.any(e[e[j]],axis=0)
two&=neg
categories={'all':neg,'reverse':reverse,'twohop':two,'both':reverse&two,'reverse_only':reverse&~two,'twohop_only':two&~reverse,'neither':neg&~(reverse|two)}
assert np.array_equal(sum(categories[k].astype(int) for k in ['both','reverse_only','twohop_only','neither']),neg.astype(int))
raw=list(csv.DictReader(open('../section4/tables/mast_scores.csv')))
rows=[]
for i in range(3):
    assert np.array_equal(np.load(d/f'mast_{i}.npz')['prob']>0,e)
    for mode in ['full','hide10','hide20','hide30','instance']:
        f=np.load(d/f'mast_{i}_{mode}.npz')
        mask=f['mask']
        pred=(f['A']>=.1)&mask
        fp=pred&neg
        ref,=[r for r in raw if r['rep']==str(i) and r['mode']==mode and r['method']=='ComInf' and r['scope']=='all']
        assert fp.sum()==int(ref['fp']) and (pred&e).sum()==int(ref['tp'])
        for label,z in categories.items():
            count=int((fp&z).sum())
            keep=int((mask&z).sum())
            rows.append(dict(rep=i,mode=mode,kind=label,eligible=int(z.sum()),survive=keep,fp=count,total_fp=int(fp.sum()),share=count/fp.sum(),fpr=count/z.sum(),survival=keep/z.sum(),conditional=count/keep if keep else ''))
save('errors',rows)
print('PASS 15 predictions matched Section 4, all FP groups partitioned')
