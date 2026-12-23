from b import here,base,design,np,p0,json,hashlib,simulate,ci
import csv,sys
from community_threshold_reference import post_processing_with_community
def count_scores(y,z):
    pos=np.sort(z[y])
    neg=np.sort(z[~y])
    left,right=[neg.searchsorted(pos,side=side) for side in ('left','right')]
    hits=len(pos)-pos.searchsorted(pos)
    return np.mean((left+right)*.5/len(neg)),np.mean(hits/(hits+len(neg)-left))

def write(name,rows):
    with (here.parent/'tables'/('E1_'+name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def threshold(a,c):
    # Only distinct partitions of the grid need evaluation. Keep the
    # original summation order and float precision, including all zeros.
    same=c[:,None]==c[None,:]
    diff=~same
    np.fill_diagonal(same,False)
    ratio=np.clip(a[same].mean()/(a[diff].mean()+1e-9),1.,5.)
    edges=np.zeros_like(same)
    grid=np.linspace(1e-6,.9,2000)
    ts=[]
    for domain,beta in [(same,ratio),(diff,1.)]:
        z=a[domain]
        counts=np.searchsorted(np.sort(z),grid)
        indices=np.r_[0,np.flatnonzero(np.diff(counts))+1]
        def error(i):
            t=grid[i]
            return abs(np.sum(1.-z[z>=t])-beta*np.sum(z[z<t]))
        t=grid[min(indices,key=error)]
        edges[domain]=z>=t
        ts.append(t)
    return edges|edges.T,ts

def scores(a,mask,prob,c=None,validate=False):
    assert a.shape==mask.shape==prob.shape and np.isfinite(a).all() and not a[~mask].any()
    ix=np.triu_indices(len(a),1)
    y=prob[ix]>0
    z=np.maximum(a,a.T)[ix]
    roc,ap=p0.rank(y,z)
    np.testing.assert_allclose([roc,ap],count_scores(y,z),atol=1e-12,rtol=0)
    out=dict(roc=roc,ap=ap)
    if c is not None:
        edges,ts=threshold(a,c)
        if validate:
            mean,g=post_processing_with_community(a,c)
            np.testing.assert_allclose(mean,np.mean(ts),rtol=0,atol=1e-12)
            assert set(g.edges())==set(zip(*np.where(np.triu(edges,1))))
        out.update(p0.metrics(y,edges[ix]),inner=ts[0],outer=ts[1])
    return out

def pair(row,s,l):
    for k in s:
        row[k+'_short']=s[k]
        row[k+'_long']=l[k]
        row[k+'_delta']=l[k]-s[k]
    return row

def fixed():
    rows=[]
    logs=(here/'logs/check_a.log').read_text().splitlines()
    for i in range(10):
        d=here.parent/'r1_extra/runs'/f'code_1000_1500_{i}'
        inp=d/'input.npz'
        assert f'{i} {digest(inp)}' in logs
        with np.load(inp) as f,np.load(d/'ComInf.npz') as s,np.load(d/'ComInfLong.npz') as l:
            assert f['rng']==1000150000+i and f['S'].shape==(1500,1000)
            np.testing.assert_array_equal(s['mask'],l['mask'])
            np.testing.assert_allclose(s['loss'],l['loss'][:100],rtol=1e-6)
            row=dict(rep=i,seed=int(f['rng']),folder=str(d.relative_to(here.parent)),sha256=digest(inp))
            for tag,z in [('short',s),('long',l)]:
                h=z['loss']
                assert np.isfinite(h).all()
                row[tag+'_steps']=len(h)
                row[tag+'_best']=int(z['chosen'])
                row[tag+'_cap']=int(len(h)==(100 if tag=='short' else 10000))
                row[tag+'_last100_change']=h[-1]-h[-100]
            rows.append(pair(row,*[scores(z['A'],z['mask'],f['prob']) for z in (s,l)]))
    write('budget',rows)
    return rows

def two_stage(scale,full_only=False,reuse=False):
    small=scale=='small'
    if reuse:
        cached=list(csv.DictReader((here.parent/'tables/E1_medium_full.csv').open()))
    rows=[]
    for r in ([0] if small else [0,2]):
        for i in range(10):
            name=f'{scale}_{i:02}_{r}'
            src=base/'runs'/name
            dest=src if small else here/'runs'/name
            info=json.loads((src/'done.json').read_text())
            sha=digest(src/'inputs.npz')
            with np.load(src/'inputs.npz') as f:
                c,prob,x,seeds,mask=[f[k] for k in ('C','prob','S','seeds','mask')]
            if small:
                for a,b in zip((c,prob,x,seeds),simulate(scale,i,2)):
                    np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(mask,p0.prune(x)[0])
            else:
                with np.load(dest/'stage1.npz') as f:
                    assert str(f['sha256'])==sha and np.array_equal(mask,f['mask'])
                    assert np.allclose(f['rho'].sum(1),1) and not f['rho'][x==0].any()
                    h1=f['loss']
            for key in (['ComInf'] if small or full_only else ['ComInf','NoReg']):
                if reuse and key=='ComInf':
                    previous=next(v for v in cached if int(v['graph'])==i and int(v['ratio'])==design['ratios'][r])
                    assert previous['sha256']==sha
                    rows.append(previous)
                    continue
                row=dict(scale=scale,graph=i,ratio=design['ratios'][r],method=key,
                    src=str(src.relative_to(here.parent)),dest=str(dest.relative_to(here.parent)),sha256=sha,
                    stage1_short=len(info['stage1'])-1,stage2_short=len(info[key]['loss'])-1)
                with np.load(src/(key+'.npz')) as f:
                    s=scores(f['A'],mask,prob,c,small or i==0)
                with np.load(dest/('budget.npz' if small else key+'.npz')) as f:
                    if small:
                        old=json.loads((dest/'budget.json').read_text())
                        steps=old['steps']
                    else:
                        assert str(f['sha256'])==sha and np.array_equal(mask,f['mask'])
                        steps=[len(h1)-1,len(f['loss'])-1]
                        row.update(best1=int(h1.argmin()),best2=int(f['loss'].argmin()))
                    row.update(stage1_long=steps[0],stage2_long=steps[1])
                    l=scores(f['A'],mask,prob,c,small or i==0)
                if small:
                    oldrow=list(csv.DictReader((base/'tables/budget.csv').open()))[i]
                    for k in ('roc','ap'):
                        np.testing.assert_allclose([s[k],l[k]],list(map(float,[oldrow[k+'_short'],oldrow[k+'_long']])),atol=1e-12)
                rows.append(pair(row,s,l))
                print(name,key,s['f1'],l['f1'],flush=True)
    write(scale+'_full' if full_only else scale,rows)
    return rows

if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='fixed':fixed()
        elif name=='medium':
            two_stage('medium',True)
            two_stage('medium',reuse=True)
        elif name=='remaining':two_stage('medium',reuse=True)
        else:two_stage(name)
