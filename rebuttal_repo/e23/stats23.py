from pathlib import Path
import csv,json,os,itertools,collections,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
here=Path(__file__).resolve().parent
base=here.parent
def write(name,rows):
    with (base/'tables'/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(path):return list(csv.DictReader(path.open()))
def load():
    rows=[]
    for group in ('a','b','rank','extra','long'):
        for p in sorted((here/group).glob('*.json')):rows+=json.loads(p.read_text())
    return rows
def holm(rows):
    families=collections.defaultdict(list)
    for r in rows:
        if isinstance(r['p'],float):families[r['family']].append(r)
    for family,rs in families.items():
        last=0
        for i,r in enumerate(sorted(rs,key=lambda r:r['p'])):
            last=max(last,min(1.,r['p']*(len(rs)-i)))
            r['holm']=last
def valid(x):return isinstance(x,(int,float)) and np.isfinite(x)
def diff(l,r,k,family,left,right):
    common=sorted(l.keys()&r.keys())
    for i in common:
        for z in ('topology','sources','labels','diffusion'):
            assert l[i][z]==r[i][z],(family,z,i)
        if l[i]['ratio']==r[i]['ratio']:assert l[i]['sha']==r[i]['sha']
    pairs=[(l[i][k],r[i][k]) for i in common if valid(l[i][k]) and valid(r[i][k])]
    n=len(pairs)
    out=dict(family=family,left=left,right=right,metric=k,count=n)
    if not n:
        return dict(out,**{x:'未取得' for x in 'lhs_mean rhs_mean delta sd low high wins p holm'.split()},reason='无可验证的成对分数')
    a,b=np.array(pairs).T
    d=a-b
    lo,hi=np.quantile(np.random.default_rng(719).choice(d,(20000,n)).mean(1),[.025,.975])
    flips=np.array(list(itertools.product((-1,1),repeat=n)))
    p=float(np.mean(abs(flips@d)>=abs(d.sum())-1e-12))
    return dict(out,lhs_mean=a.mean(),rhs_mean=b.mean(),delta=d.mean(),sd=d.std(ddof=1) if n>1 else '未取得',
                low=lo,high=hi,wins=int((d>0).sum()),p=p,holm='',reason='' if n==len(common) else '部分重放缺失')
fields='batch case n m ratio domain'.split()
metrics=['roc','ap','f1','precision','recall']
def summary(rs):
    first=next(iter(rs.values()))
    out={k:first[k] for k in fields+['method','kind','rule']}
    out['reps']=len(rs)
    for k in metrics+['activation','within','outside','groups']:
        vals=[r[k] for r in rs.values() if valid(r[k])]
        out[k+'_n']=len(vals)
        out[k]=np.mean(vals) if vals else '未取得'
        out[k+'_sd']=np.std(vals,ddof=1) if len(vals)>1 else '未取得'
    out['single_group']=sum(r['groups']==1 for r in rs.values())
    out['reason']='、'.join(sorted(set(r['reason'] for r in rs.values() if r['reason'])))
    if out['precision_n']<len(rs):out['reason']+=' 部分轮次未选边，精确率无定义'
    return out
def coverage(rows):
    old=read(here/'inventory_before.csv')
    gaps={(r['case'],int(r['nodes']),int(r['cascades']),int(i),r['method']) for r in old for i in r['npz_not_in_csv'].split()}
    assert len(gaps)==479
    found=set()
    cov=[]
    for r in rows:
        if r['domain']!='union':continue
        key=tuple(r[k] for k in ['case','n','m','rep','method'])
        gap=key in gaps
        if gap:found.add(key)
        cov.append(dict(**{k:r[k] for k in fields+['rep','method','folder','sha','loops_removed','kind','reason']},
            old_gap=int(gap),status='已核验' if r['kind']!='edges' else '只有边集',stored='edges' if r['kind'] in ('gain','lift','edges') else 'scores'))
    assert found==gaps,(len(found),list(gaps-found)[:5])
    write('E2_coverage',cov)
def run(rows):
    groups=collections.defaultdict(dict)
    for r in rows:
        key=tuple(r[k] for k in fields+[ 'method'])
        assert r['rep'] not in groups[key],key
        groups[key][r['rep']]=r
    sums=[summary(rs) for rs in groups.values()]
    write('E2_runs',rows)
    write('E2_metrics',sums)
    pairs=[]
    for key,rs in groups.items():
        b,c,n,m,ratio,domain,method=key
        if b=='A' and method not in ['TWIND','SIDN','TENDS','K-Lifts','DNIT_sample','PIND_proj','Fig5']:continue
        if b=='B' and (ratio!=1 or method not in ['MI','MICommunity','TWIND','SIDN']):continue
        lhs=groups[key[:-1]+('ComInf',)]
        assert lhs.keys()==rs.keys()
        for k in metrics[:3]:
            pairs.append(dict(zip(fields,key[:-1]),**diff(lhs,rs,k,'/'.join(map(str,key[:-1])),'ComInf',method)))
    holm(pairs)
    write('E2_pairs',pairs)
    def select(b,c,ratio,method):
        n=100 if c=='small' else 1000
        m=1000 if b=='A' else 100 if c=='small' else 1500
        rs=groups[b,c,n,m,ratio,'union',method]
        assert len(rs)==10,(b,c,ratio,method,len(rs))
        return rs
    tasks={i:[] for i in range(1,6)}
    def test(j,b,c,r,left,right,ks,ratio_ref=None):
        l=select(b,c,r,left)
        ref=ratio_ref or r
        rc='two' if b=='A' and ratio_ref else c
        h=select(b,rc,ref,right)
        for k in ks:
            tasks[j].append(dict(batch=b,scale=c,ratio=r,reference=ref,**diff(l,h,k,f'E3.{j}/'+(c if b=='B' else 'A'),left,right)))
    for b,c,ratios in [('A','two',[2]),('A','equal',[1]),('B','small',[2,1.5,1,.5]),('B','medium',[2,1.5,1,.5])]:
        for r in ratios:
            if r!=2:test(1,b,c,r,'ComInf','ComInf',metrics[:2],2)
            test(1,b,c,r,'ComInf','None' if b=='A' else 'NoCommunity',metrics[:2])
    for other in ['ComInf','None']:test(2,'A','two',2,'Detected',other,metrics[:2])
    for c in ['small','medium']:
        for a,b in [('MICommunity','MI'),('ComInf','MICommunity'),('ComInf','MI')]:
            test(3,'B',c,2,a,b,metrics[:2])
        for r in pairs:
            if r['case']==c and r['batch']=='B':tasks[4].append(dict(batch='B',scale=c,ratio=1,reference=1,**{k:v for k,v in r.items() if k not in fields}))
        for a,b in [('ComInf','RegGlobal'),('NoRegDual','NoCommunity'),('ComInf','NoRegDual'),('RegGlobal','NoCommunity')]:
            test(5,'B',c,2,a,b,metrics[2:])
    for j,rs in tasks.items():
        if j!=4:holm(rs)
        for row in rs:
            for tag,method,r in [('lhs',row['left'],row['ratio']),('rhs',row['right'],row['reference'])]:
                scale='two' if row['batch']=='A' and r==2 else row['scale']
                g=summary(select(row['batch'],scale,r,method))
                for k in [row['metric']+'_sd','groups','single_group','within','outside','activation']:
                    row[tag+'_'+('sd' if k.endswith('_sd') else k)]=g[k]
        write('E3_'+str(j),rs)
    coverage(rows)
if __name__=='__main__':run(load())
