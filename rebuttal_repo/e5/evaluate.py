from run import base,np,cfg,hashlib,json
import ast,csv,sys,math
sys.path.insert(0,str(base.parent/'e23'))
from stats23 import write,read,diff,holm
tables=base.parent/'tables'
source=base.parent/'scripts/p0.py'
tree=ast.parse(source.read_text())
tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('metrics','rank')]
exec(compile(tree,str(source),'exec'))
def score(y,z,t):
    roc,ap=rank(y,z)
    # Independently count wins, ties and precision at each positive's score.
    a,b=np.sort(z[y]),np.sort(z[~y])
    l,r=b.searchsorted(a),b.searchsorted(a,'right')
    tp=len(a)-a.searchsorted(a)
    np.testing.assert_allclose([roc,ap],[np.mean((l+r)/2/len(b)),np.mean(tp/(tp+len(b)-l))],rtol=0,atol=1e-12)
    return dict(roc=roc,ap=ap,**metrics(y,z>=t))
def check_loss(x,p):
    # Independent scalar-target likelihood for checking the pilot.
    loss=0.
    for j in range(len(p)):
        co=x[:,j]>0
        miss=np.prod(1-x*p[:,j],axis=1)
        loss-=np.log(np.maximum(1-miss[co],cfg['floor'])).sum()
        loss-=np.log1p(-p[:,j])@np.sum(x!=x[:,j,None],axis=0)
    return loss
def main(extended=False):
    rows,training,pairs,missing,ordered,summary=[],[],[],[],[],[]
    archived={(r['case'],int(r['rep'])):r for r in read(tables/'E2_runs.csv')
              if r['batch']=='B' and r['ratio']=='2' and r['method']=='ComInf'}
    for scale in ['small','medium']:
        ref=read(tables/('E1_small.csv' if scale=='small' else 'E1_medium_full.csv'))
        for i in range(10):
            name=f'{scale}_{i:02}_0'
            folder=base/('extended' if extended else 'runs')/name
            info=json.loads((folder/'fit.json').read_text())
            assert info['version']==hashlib.sha256((base/'config.json').read_bytes()+(base/'model.py').read_bytes()).hexdigest()
            src=base.parent/'section3/runs'/name/'inputs.npz'
            old=next(r for r in ref if int(r['graph'])==i and r['ratio']=='2')
            assert info['sha']==hashlib.sha256(src.read_bytes()).hexdigest()==old['sha256']
            assert archived[scale,i]['sha']==info['sha']
            with np.load(src) as f:p,c,x=f['prob'],f['C'],f['S']
            n=len(c)
            assert p.shape==(n,n) and np.array_equal(p,p.T)
            ix=np.triu_indices(n,1)
            y=p[ix]>0
            meta=dict(scale=scale,graph=i,sha=info['sha'])
            missing.append(dict(**meta,method='LIPN',roc='待验证',ap='待验证',f1='待验证',delta='待验证',reason='未核验作者实现和退火规则'))
            training.append(info)
            with np.load(folder/'scores.npz') as f:
                for variant in ['start','annealed']:
                    a=f[variant]
                    assert a.shape==(n,n) and np.isfinite(a).all() and not a.diagonal().any()
                    assert a.min()>=0 and a.max()<=1 and not a[~f['mask']].any()
                    if scale=='small' and i==0:
                        expect=info['best_loss'] if variant=='annealed' else min(info['initial_loss'],info['em_loss'])
                        np.testing.assert_allclose(check_loss(x.astype(float),a),expect,atol=1e-6,rtol=0)
                        print('pilot loss checked',variant,expect)
                    z=np.maximum(a,a.T)[ix]
                    result=score(y,z,cfg['epsilon'])
                    row=dict(**meta,variant=variant,epsilon=cfg['epsilon'],**result)
                    for t in cfg['sensitivity']:
                        row[f'f1_at_{t}']=metrics(y,z>=t)['f1']
                    for budget in ['short','long']:
                        for k in ('roc','ap','f1'):
                            refval=float(old[k+'_'+budget])
                            row[f'ComInf_{budget}_{k}']=refval
                            row[f'delta_{budget}_{k}']=refval-result[k]
                    rows.append(row)
                    if variant=='annealed':
                        off=~np.eye(n,dtype=bool)
                        same=c[:,None]==c
                        for key,sel in [('all',off),('within',off&same),('cross',off&~same)]:
                            truth=p[sel]>0
                            err=a[sel]-p[sel]
                            item=dict(**meta,group=key,ordered_pairs=len(err),true_edges=int(truth.sum()),
                                      prevalence=truth.mean(),**score(truth,a[sel],cfg['epsilon']))
                            for tag,e in [('all',err),('positive',err[truth])]:
                                item['mae_'+tag]=abs(e).mean()
                                item['rmse_'+tag]=np.sqrt(np.mean(e**2))
                            ordered.append(item)
        for variant in ['start','annealed']:
            subset=[r for r in rows if r['scale']==scale and r['variant']==variant]
            assert len(subset)==10
            for k in ['roc','ap','f1','f1_at_0.01','f1_at_0.1']:
                vals=np.array([r[k] for r in subset])
                lo,hi=np.quantile(np.random.default_rng(719).choice(vals,(20000,10)).mean(1),[.025,.975])
                summary.append(dict(scale=scale,variant=variant,metric=k,n=10,mean=vals.mean(),sd=vals.std(ddof=1),low=lo,high=hi))
            for budget in ['short','long']:
                for k in ['roc','ap','f1']:
                    def pack(field):
                        return {r['graph']:{**archived[scale,r['graph']],k:r[field]} for r in subset}
                    pairs.append(dict(scale=scale,**diff(pack(f'ComInf_{budget}_{k}'),pack(k),k,
                        f'{scale}/{budget}/{variant}','ComInf_'+budget,variant)))
    holm(pairs)
    for name,items in [('author',missing),('training',training),('variant_runs',rows),('variant_summary',summary),
                       ('variant_pairs',pairs),('variant_ordered',ordered)]:
        if not extended or name!='author':write(('E5_extended_' if extended else 'E5_')+name,items)
    stats=[]
    for scale in ('small','medium'):
        for part in ('all','within','cross'):
            sub=[r for r in ordered if r['scale']==scale and r['group']==part]
            for k in ('prevalence','ap','f1','precision','recall','mae_all','mae_positive','rmse_all','rmse_positive'):
                v=np.array([r[k] for r in sub if r[k] is not None])
                if not len(v):continue
                low,high=np.quantile(np.random.default_rng(719).choice(v,(20000,len(v))).mean(1),[.025,.975])
                stats.append(dict(scale=scale,group=part,metric=k,n=len(v),mean=v.mean(),low=low,high=high))
    write('E5_extended_variant_ordered_summary' if extended else 'E5_variant_ordered_summary',stats)
    print('checked 20 graphs, 40 score matrices, 60 ordered groups')
if __name__=='__main__':main('--extended' in sys.argv)
