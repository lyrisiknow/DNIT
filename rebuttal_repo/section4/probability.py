from audit import save
from experiment import inputs,np
rows=[]
for scale in ['small','medium']:
    for i in range(10):
        f=inputs(scale,i)
        c,p=f['C'],f['prob']
        equal=c[:,None]==c
        off=~np.eye(len(c),dtype=bool)
        for method in ['ComInf','NoReg','Oracle']:
            a=np.load(f'../section3/runs/{scale}_{i:02}_0/{method}.npz')['A']
            assert not a[~f['mask']].any() and a.min()>=0 and a.max()<=1
            for scope,d in [('all',off),('in',equal&off),('out',~equal)]:
                row=dict(scale=scale,rep=i,method=method,scope=scope)
                for title,m in [('edges',d&(p>0)),('pairs',d)]:
                    error=a[m]-p[m]
                    row['mae_'+title]=abs(error).mean()
                    row['rmse_'+title]=np.sqrt(np.square(error).mean())
                row['pruned_edges']=int((d&(p>0)&~f['mask']).sum())
                rows.append(row)
save('probability',rows)
