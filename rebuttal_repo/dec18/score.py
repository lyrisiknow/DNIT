from train import extend,base,root,digest,np,p0,sys
import csv,json
from pathlib import Path
def write(name,rows):
    with (root/'tables'/('R3_1218_'+name+'.csv')).open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def read(name):
    return list(csv.DictReader((root/'tables'/name).open()))
def stats(x):
    x=np.array(x,float)
    low,high=np.quantile(np.random.default_rng(719).choice(x,(20000,len(x))).mean(1),[.025,.975])
    return dict(mean=x.mean(),sd=x.std(ddof=1),low=low,high=high,positive=int((x>0).sum()))
def inputs(kind,i,m,r=0):
    folder=Path(__file__).resolve().parent/'nested' if kind=='mast' else base
    d=folder/'runs'/f'{kind}_{i}_{m}_{r}'
    path=d/'inputs.npz'
    sha=digest(path)
    with np.load(path) as f:
        c,p,x,s,mask=[f[k] for k in ('C','prob','S','seeds','mask')]
        src=root/(f'section4/runs/mast_{i}.npz' if kind=='mast' else f'section3/runs/medium_{i:02}_{r}/inputs.npz')
        assert str(f['source_sha'])==digest(src)
    with np.load(src) as orig:
        for z,k in [(c,'C'),(p,'prob')]:np.testing.assert_array_equal(z,orig[k])
        n=min(m,len(orig['S']))
        for z,k in [(x,'S'),(s,'seeds')]:np.testing.assert_array_equal(z[:n],orig[k][:n])
    np.testing.assert_array_equal(mask,p0.prune(x)[0])
    return d,sha,c,p,x,s,mask

def get(d,sha,tag,mask):
    with np.load(d/(tag+'.npz')) as f:
        assert str(f['sha'])==sha
        a=f['A']
        assert a.shape==mask.shape and np.isfinite(a).all() and not a[~mask].any() and not a.diagonal().any()
        h=f['loss']
        assert np.isfinite(h).all()
        return a,len(h)-1,int(np.argmin(h))
def rank(p,a):
    ix=np.triu_indices(len(p),1)
    z=np.maximum(a,a.T)[ix]
    y=p[ix]>0
    roc,ap=p0.rank(y,z)
    pos=np.sort(z[y])
    hit=len(pos)-pos.searchsorted(pos)
    np.testing.assert_allclose(ap,(hit/(len(z)-np.sort(z).searchsorted(pos))).mean(),rtol=0,atol=1e-12)
    return roc,ap

def ratios(short=False):
    rows=[]
    for i in range(10):
        for r,ratio in enumerate((2,1.5,1,.5)):
            d,sha,c,p,x,s,mask=inputs('lfr',i,1000,r)
            ix=np.triu_indices(len(c),1)
            same=c[ix[0]]==c[ix[1]]
            y=p[ix]>0
            if r==0:ref=(c,p>0,s)
            else:
                for z,b in zip((c,p>0,s),ref):np.testing.assert_array_equal(z,b)
            a,n,j=get(d,sha,'short',mask)
            roc,ap=rank(p,a)
            row=dict(graph=i,ratio=ratio,sha=sha,short_roc=roc,short_ap=ap,short_steps=n,activation=x.sum(1).mean())
            if r==0:
                mi=p0.sim['fast_mi_and_prob'](x.T.astype(float))[1][ix]
                mi/=max(mi.max(),1e-12)
                for name,z in [('mi',mi),('mic',mi+.1*same)]:
                    row[name+'_roc'],row[name+'_ap']=p0.rank(y,z)
                if not short:
                    a,n,j=get(d,sha,'long',mask)
                    row['long_roc'],row['long_ap']=rank(p,a)
                    row['long_steps']=n
                    for k in ['roc','ap']:row['delta_'+k]=row['long_'+k]-row['mic_'+k]
                    for budget in ['long','short']:
                        check=read(f'R3_Q1_medium_{budget}.csv')[i]
                        assert sha==check['sha']
                        for k in ['roc','ap']:np.testing.assert_allclose(row[budget+'_'+k],float(check[k]),atol=1e-12,rtol=0)
            rows.append(row)
    write('ratios_short' if short else 'ratios',rows)
    summary=[]
    for r in [2,1.5,1,.5]:
        group=[z for z in rows if z['ratio']==r]
        for k in group[0]:
            if k in ('graph','ratio','sha'):continue
            summary.append(dict(ratio=r,key=k,**stats([z[k] for z in group])))
    write('ratios_short_summary' if short else 'ratios_summary',summary)
def mast():

    rows=[]
    prev={}
    for m in (500,1000,1500,2000,2500):
        for i in range(3):
            d,sha,c,p,x,s,mask=inputs('mast',i,m)
            if i in prev:
                for a,b in zip(prev[i],(x,s)):np.testing.assert_array_equal(a,b[:m-500])
            prev[i]=(x,s)
            a,n,j=get(d,sha,'long',mask)
            u,v=np.where((p>0)&(p.T==0))
            def measure(z):
                forward=z[u,v]
                back=z[v,u]
                correct=int((forward>back).sum())
                rev=int((forward<back).sum())
                tied=int((forward==back).sum())
                assert correct+rev+tied==len(u)==10100
                return dict(correct=correct,reversed=rev,tied=tied,accuracy=(correct+.5*tied)/len(u))
            if m==500:
                with np.load(root/f'section4/runs/mast_{i}_full.npz') as f:
                    np.testing.assert_array_equal(f['X'],x)
                    np.testing.assert_array_equal(f['mask'],mask)
                    for k,val in measure(f['A']).items():
                        assert val==float(read('R3_direction_mast.csv')[i][k])
            rows.append(dict(m=m,rep=i,sha=sha,steps=n,best=j,both_pruned=int((~mask[u,v]&~mask[v,u]).sum()),**measure(a)))
    write('mast',rows)
    write('mast_summary',[dict(m=m,**stats([z['accuracy'] for z in rows if z['m']==m])) for m in (500,1000,1500,2000,2500)])
def seeds():
    rows=[]
    prev={}
    for m in (500,1000,1500,2000,2500):
        for i in range(10):
            d,sha,c,p,x,s,mask=inputs('lfr',i,m)
            if m==1500:prev[i]=(x,s)
            if m>1500:
                # The original LFR extension uses m-dependent RNG offsets.
                expected=extend(*prev[i],p,m,182000+i)
                for a,b in zip(expected,(x,s)):np.testing.assert_array_equal(a,b)
            with np.load(d/'stage1.npz') as f:
                assert str(f['sha'])==sha
                rho=f['rho']
                h=f['loss']
                assert np.isfinite(rho).all() and np.allclose(rho.sum(1),1) and not rho[x==0].any()
            order=np.argsort(-np.where(x>0,rho,-np.inf),axis=1,kind='stable')[:,:5]
            top,hits=[int((order[:,:k]==s[:,None]).any(1).sum()) for k in [1,5]]
            a,steps,_=get(d,sha,'long',mask)
            b,rsteps,_=get(d,sha,'random',mask)
            with np.load(d/'random.npz') as f:
                np.testing.assert_array_equal(f['chosen'],(np.random.default_rng(41000+i).random(x.shape)*x).argmax(1))
            ap=rank(p,a)[1]
            random=rank(p,b)[1]
            if m==1000:
                ref=read('R3_Q1_medium_long.csv')[i]
                assert ref['sha']==sha and float(ref['ap'])==ap
            if m==1500:
                ref=read('R3_seed_1500.csv')[i]
                assert int(ref['hits1'])==top and int(ref['hits5'])==hits and float(ref['posterior_pr_auc'])==ap
            rows.append(dict(m=m,graph=i,sha=sha,stage1=len(h)-1,long_steps=steps,random_steps=rsteps,hit1=top,hit5=hits,
                top1=top/m,hits5=hits/m,ap=ap,random=random,delta=ap-random))
    write('seeds',rows)
    write('seeds_summary',[dict(m=m,key=k,**stats([z[k] for z in rows if z['m']==m])) for m in (500,1000,1500,2000,2500) for k in ('top1','hits5','ap','random','delta')])
if __name__=='__main__':
    for mode in sys.argv[1:]:
        {'ratios':ratios,'short':lambda:ratios(True),'mast':mast,'seeds':seeds}[mode]()
        print(mode,'verified')
