from medium1000 import root,base,dest,version,cfg,hashlib,np,json,csv
from evaluate import score,write,read
def summarize():
    refs={int(r['i']):r for r in read(root/'tables/R3_5000_check_1000.csv')}
    rows=[]
    ix=np.triu_indices(1000,1)
    for i in range(10):
        d=root/f'dec18/runs/lfr_{i}_1000_0'
        out=dest/f'graph_{i}'
        info=json.loads((out/'fit.json').read_text())
        sha=hashlib.sha256((d/'inputs.npz').read_bytes()).hexdigest()
        assert sha==refs[i]['sha']==info['sha'] and info['version']==version
        with np.load(d/'inputs.npz') as f:
            y=f['prob'][ix]>0
            assert np.array_equal(f['prob'],f['prob'].T)
        row=dict(graph=i,sha=sha,em_steps=info['em_steps'],converged=info['converged'],seed=info['seed'])
        for tag,path,key in [('LIPN_variant',out/'scores.npz','annealed'),('ComInf',d/'post5000.npz','A')]:
            with np.load(path) as f:
                a=f[key]
                assert np.isfinite(a).all() and not a.diagonal().any() and a.min()>=0 and a.max()<=1
                if key=='annealed':assert not a[~f['mask']].any()
                else:assert str(f['sha'])==sha
            metrics=score(y,np.maximum(a,a.T)[ix],cfg['epsilon'])
            for k in ('roc','ap'):
                row[tag+'_'+k]=metrics[k]
                if key=='A':np.testing.assert_allclose(metrics[k],float(refs[i]['post5000_'+k]),rtol=0,atol=1e-12)
        rows.append(row)
    assert len({r['sha'] for r in rows})==10
    summary=[]
    for tag in ['LIPN_variant','ComInf']:
        group=dict(method=tag,n=10)
        for k in ('roc','ap'):
            v=[r[tag+'_'+k] for r in rows]
            group[k]=float(np.mean(v))
            group[k+'_sd']=float(np.std(v,ddof=1))
        summary.append(group)
    write('R3_LIPN_variant_medium1000_runs',rows)
    write('R3_LIPN_variant_medium1000_summary',summary)
    print(summary,flush=True)
if __name__=='__main__':summarize()
