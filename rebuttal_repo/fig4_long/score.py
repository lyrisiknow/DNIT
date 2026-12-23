"""Score paired ComInf runs. Invoke from rebuttal_work after training."""
from pathlib import Path
import ast,csv,hashlib
import numpy as np
root=Path(__file__).resolve().parents[1]
tables=root/'tables'
code=root/'scripts/p0.py'
tree=ast.parse(code.read_text())
tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='rank']
exec(compile(tree,str(code),'exec'))
ix=np.triu_indices(1000,1)
assert len(ix[0])==499500

def read(name):
    with (tables/name).open() as stream:return list(csv.DictReader(stream))

def write(name,rows):
    with (tables/name).open('w') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def ap(a,mask,y):
    assert a.shape==mask.shape==(1000,1000)
    assert np.isfinite(a).all() and not a[~mask].any()
    z=np.maximum(a,a.T)[ix]
    result=rank(y,z)[1]
    # Each positive contributes precision at its entire tie group's endpoint.
    pos=np.sort(z[y])
    hit=len(pos)-np.searchsorted(pos,pos)
    total=len(z)-np.searchsorted(np.sort(z),pos)
    np.testing.assert_allclose(result,np.mean(hit/total),atol=1e-12,rtol=0)
    return result

def main():
    prior={int(r['beta']):r for r in read('R1_fig4_first5.csv')}
    saved={(int(r['m']),int(r['rep']),r['method']):r for r in read('E2_runs.csv')
           if r['case']=='code' and r['domain']=='union' and r['n']=='1000'}
    rows=[]
    summaries=[]
    fixed=None
    for b in [500,1000,1500,2000,2500]:
        for i in range(10 if b==1500 else 5):
            d=root/'r1_extra/runs'/f'code_1000_{b}_{i}'
            path=d/'input.npz'
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            assert sha==saved[b,i,'ComInf']['sha']
            with np.load(path) as f:
                s,p,c=f['S'],f['prob'],f['C']
                assert s.shape==(b,1000) and s.sum(1).min()>=3 and s[np.arange(b),f['seeds']].all()
                seed=int(f['rng'])
                assert seed==10**9+100*b+i
                if fixed is None:fixed=(p,c)
                assert np.array_equal(p,fixed[0]) and np.array_equal(c,fixed[1])
                y=p[ix]>0
            with np.load(d/'ComInf.npz') as short,np.load(d/'ComInfLong.npz') as long:
                mask=short['mask']
                np.testing.assert_array_equal(mask,long['mask'])
                h=long['loss']
                assert np.isfinite(h).all() and len(short['loss'])==100
                np.testing.assert_array_equal(short['loss'],h[:100])
                best=np.inf
                for step,loss in enumerate(h,1):
                    if loss<best-1e-5:
                        best=loss
                        chosen=step
                    elif step-chosen>=100:assert step==len(h)
                assert chosen==long['chosen'] and (len(h)==10000 or len(h)-chosen==100)
                a=ap(short['A'],mask,y)
                z=ap(long['A'],mask,y)
                np.testing.assert_allclose(a,float(saved[b,i,'ComInf']['ap']),atol=1e-12,rtol=0)
                if i<5:np.testing.assert_allclose(a,float(prior[b][f'AP_rep{i}']),atol=1e-12,rtol=0)
                if b==1500:np.testing.assert_allclose(z,float(saved[b,i,'ComInfLong']['ap']),atol=1e-12,rtol=0)
                rows.append(dict(beta=b,rep=i,main=int(i<5),seed=seed,input_sha256=sha,folder=str(d.relative_to(root)),
                    short_steps=100,short_best=int(short['chosen']),long_steps=len(h),long_best=chosen,
                    stop='cap' if len(h)==10000 else 'patience',AP_short=a,AP_long=z,delta=z-a))
        for count in ([5,10] if b==1500 else [5]):
            sub=[r for r in rows if r['beta']==b and r['rep']<count]
            assert len(sub)==count
            group=dict(beta=b,n_batches=count,cap_hits=sum(r['stop']=='cap' for r in sub),
                       min_steps=min(r['long_steps'] for r in sub),max_steps=max(r['long_steps'] for r in sub))
            for k in ('AP_short','AP_long','delta'):
                x=np.array([r[k] for r in sub])
                group[k]=x.mean()
                group[k+'_sample_sd']=x.std(ddof=1)
            group['positive']=int((x>0).sum())
            group['low'],group['high']=np.quantile(np.random.default_rng(719).choice(x,(20000,count)).mean(1),[.025,.975])
            if b==1500:
                assert f"{group['AP_long']:.5f}"==('0.27539' if count==5 else '0.27729')
                assert f"{group['AP_long_sample_sd']:.5f}"==('0.00582' if count==5 else '0.00560')
                tw=np.array([float(saved[b,j,'TWIND']['ap']) for j in range(count)])
                print('TWIND',count,tw.mean(),tw.std(ddof=1),group['AP_long']-tw.mean())
            summaries.append(group)
            print(b,count,*(round(float(z),6) for z in list(group.values())[2:]))
    write('R1_fig4_long_runs.csv',rows)
    write('R1_fig4_long_summary.csv',summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    main=[r for r in summaries if r['n_batches']==5]
    for ax,k,title,col in zip(axes,['AP_short','AP_long'],['100 steps','Up to 10,000 steps'],['#21588c','#097964']):
        for r in main:
            pts=[t[k] for t in rows if t['beta']==r['beta'] and t['main']]
            ax.scatter(r['beta']+np.arange(-2,3)*20,pts,s=14,alpha=.5,color=col)
        x=[r['beta'] for r in main]
        ax.errorbar(x,[r[k] for r in main],yerr=[r[k+'_sample_sd'] for r in main],capsize=4,marker='o',color=col)
        ax.set(title=title,xticks=x,xlabel='Cascades (β)',ylabel='PR-AUC (AP)')
        ax.grid(axis='y',alpha=.2)
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle('Fixed 1,000-node LFR graph · mean ± sample SD of 5 batches · separate y-scales',fontsize=11)
    fig.savefig(root/'figures/R1_fig4_long.png',dpi=180)
if __name__=='__main__':main()
