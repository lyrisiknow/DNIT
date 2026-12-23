from common import *
rows=[]
for i in range(10):
    folder=Path(f'../section3/runs/medium_{i:02}_0')
    data=np.load(folder/'inputs.npz')
    a=np.load(folder/'ComInf.npz')['A']
    ix=np.triu_indices(len(a),1)
    y=data['prob'][ix]>0
    roc,ap=p0.rank(y,np.maximum(a,a.T)[ix])
    for b in [.5,1.,2.]:
        pred,ts=threshold(a,data['C'],b)
        rows.append(dict(rep=i,beta=b,tin=ts[0],tout=ts[1],ap=ap,roc=roc,**p0.metrics(y,pred[ix])))
save('medium',rows)
