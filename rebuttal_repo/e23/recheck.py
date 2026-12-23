from measure import *
for d in sorted((base/'section3/runs').glob('*_*_*')):
    path=here/'b'/(d.name+'.json')
    rows=json.loads(path.read_text())
    f=np.load(d/'inputs.npz')
    for j,key in enumerate(['ComInf','NoReg']):
        a=np.load(d/(key+'.npz'))['A']
        for k,h in enumerate([threshold(a,f['C'])[0],global_edges(a)]):
            ix=np.triu_indices(len(a),1)
            metrics=p0.metrics(f['prob'][ix]>0,(h|h.T)[ix])
            if metrics['f1']!=rows[2*j+k]['f1']:print('updated',d,key,k)
            rows[2*j+k].update(metrics)
    path.write_text(json.dumps(rows,default=lambda x:x.item()))
    print(d.name,'checked')
