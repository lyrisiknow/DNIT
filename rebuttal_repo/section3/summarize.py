from evaluate import base,design,np,json,baseline
from itertools import product
import csv

def write(name,rows):
    with (base/'tables'/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:'NA' if v is None else v for k,v in row.items()})

def stats(values):
    a=np.array(values,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a):return dict(count=0,mean=None,sd=None,low=None,high=None)
    samples=np.random.default_rng(719).choice(a,(20000,len(a))).mean(1)
    low,high=np.quantile(samples,[.025,.975])
    return dict(count=len(a),mean=a.mean(),sd=a.std(ddof=1) if len(a)>1 else None,low=low,high=high)

def holm(rows):
    ordered=sorted(rows,key=lambda row:row['p'])
    floor=0
    for i,row in enumerate(ordered):
        floor=max(floor,min(1.,row['p']*(len(rows)-i)))
        row['holm']=floor

def difference(a,b):
    delta=a-b
    delta=delta[np.isfinite(delta)]
    signs=np.asarray(list(product([-1,1],repeat=len(delta))))
    p=np.mean(abs(signs@delta)>=abs(delta.sum())-1e-12) if len(delta) else None
    return dict(**stats(delta),wins=int((delta>0).sum()),losses=int((delta<0).sum()),p=p,holm=None)

runs=[]
spread=[]
summary=[]
pairs=[]
seeds=[]
losses=[]
for scale,(n,m) in design['scales'].items():
    primary=[]
    secondary=[]
    for i in range(10):
        for r,ratio in enumerate(design['ratios']):
            folder=base/'runs'/f'{scale}_{i:02}_{r}'
            data=baseline(folder)
            assert len(data['rows'])==10
            assert all(row['tp']+row['fp']+row['tn']+row['fn']==n*(n-1)//2 for row in data['rows'])
            runs.extend(data['rows'])
            spread.append(data['spread'])
            info=json.loads((folder/'done.json').read_text())
            for key in ['stage1','ComInf','NoReg','Oracle','Random']:
                trace=np.array(info[key] if key=='stage1' else info[key]['loss'])
                losses.append(dict(scale=scale,graph=i,ratio=ratio,model=key,steps=len(trace)-1,
                                   best_step=trace.argmin(),start=trace[0],last=trace[-1],best=trace.min(),last10_drop=trace[-11]-trace[-1]))
            with np.load(folder/'inputs.npz') as f:
                s,c,truth=f['S'],f['C'],f['seeds']
                edges=f['prob']>0
                if r==0: ref=edges,c,truth
                assert all(np.array_equal(a,b) for a,b in zip(ref,(edges,c,truth)))
            multi=s.sum(1)>1
            with np.load(folder/'stage1.npz') as f:
                rho=f['rho']
                for key,guess in [('ComInf',rho.argmax(1)),('Random',f['random']),('Oracle',truth)]:
                    matched=guess==truth
                    seeds.append(dict(scale=scale,graph=i,ratio=ratio,method=key,observed=int(s[np.arange(m),truth].sum()),
                        total=m,multi=int(multi.sum()),accuracy_multi=matched[multi].mean(),accuracy=matched.mean(),
                        random_expectation=(1/s.sum(1)).mean()))
    for ratio in design['ratios']:
        group=[row for row in runs if row['scale']==scale and row['ratio']==ratio]
        def vals(name,metric):
            return np.array([row[metric] for row in group if row['method']==name],float)
        for method in dict.fromkeys(row['method'] for row in group):
            for metric in ['f1','precision','recall','mcc','roc','ap','accuracy','hits5','seconds']:
                summary.append(dict(scale=scale,ratio=ratio,method=method,metric=metric,**stats(vals(method,metric))))
        for lhs,rhs in [('ComInf','NoCommunity'),('ComInf','MICommunity'),('ComInf','TWIND'),('ComInf','SIDN'),
                        ('ComInf','RegGlobal'),('NoRegDual','NoCommunity'),('ComInf','NoRegDual'),
                        ('RegGlobal','NoCommunity'),('ComInf','Random'),('ComInf','Oracle'),('MICommunity','MI')]:
            for metric in ['f1','ap','mcc','accuracy','hits5']:
                a,b=vals(lhs,metric),vals(rhs,metric)
                if not np.isfinite(a-b).any():continue
                row=dict(scale=scale,ratio=ratio,lhs=lhs,rhs=rhs,metric=metric,**difference(a,b))
                if metric=='f1' and lhs=='ComInf' and rhs in ['NoCommunity','MICommunity','TWIND','SIDN']:
                    primary.append(row)
                    row['family']='primary'
                else:
                    secondary.append(row)
                    row['family']='exploratory'
                pairs.append(row)
    assert len(primary)==16
    holm(primary)
    holm(secondary)
for file,rows in [('runs',runs),('spread',spread),('summary',summary),('pairs',pairs),('seed',seeds),('training',losses)]:
    write(file+'.csv',rows)
print('Complete',len(runs),'rows',len(spread),'datasets')
