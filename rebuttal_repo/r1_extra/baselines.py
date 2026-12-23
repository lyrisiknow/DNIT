from data import *
import ctypes as ct,math,time
sys.path.insert(0,str(root.parent/'section3'))
from compare import sidn
def lifts(x,seeds,k):
    m,n=x.shape
    num=np.bincount(seeds,minlength=n)
    a=np.zeros((n,n))
    np.add.at(a,seeds,x)
    a=a/np.maximum(1,num[:,None])-x.mean(0)
    a[num==0]=-1e9
    ix=np.triu_indices(n,1)
    order=np.argsort(-np.maximum(a,a.T)[ix],kind='stable')[:k]
    h=np.zeros_like(a,bool)
    h[ix[0][order],ix[1][order]]=True
    return h
def two_means(x):
    a,b=x.min(),x.max()
    for _ in range(300):
        low=x<=(a+b)/2
        if low.all():break
        u,v=x[low].mean(),x[~low].mean()
        if u==a and v==b:break
        a,b=u,v
    return x[low].max()
def info(x,imi=False):
    m,n=x.shape
    s=x.sum(0)
    joint=x.T@x
    val=np.zeros((n,n))
    for a,b in ([(1,1),(0,0),(1,0),(0,1)] if imi else [(0,0),(0,1),(1,0),(1,1)]):
        counts=joint if a and b else s[:,None]-joint if a else s[None,:]-joint if b else m-s[:,None]-s[None,:]+joint
        p=counts/m
        denom=np.outer((s if a else m-s)/m,(s if b else m-s)/m)
        ok=p>0
        term=p[ok]*np.log2(p[ok]/denom[ok])
        val[ok]+= -abs(term) if imi and a!=b else term
    np.fill_diagonal(val,0)
    return val
def greedy(x,mode):
    m,n=x.shape
    mat=info(x,mode)
    ix=np.triu_indices(n,1)
    z=mat[ix]
    if mode:tau=two_means(z[z>=0]) if (z>=0).any() else 0
    else:
        c=z.max()
        for _ in range(50):
            v=z[abs(z-c)<abs(z)]
            if not len(v) or abs(v.mean()-c)<1e-6:break
            c=v.mean()
        tau=z[abs(z)<=abs(z-c)].max()
    h=np.zeros_like(mat,bool)
    data=np.zeros((n,(m+63)//64),np.uint64)
    packed=np.packbits(x.T.astype(np.uint8),axis=1,bitorder='little')
    data.view(np.uint8)[:,:packed.shape[1]]=packed
    lf=np.array([math.lgamma(j+1) for j in range(m+2)])
    fn=ct.CDLL(str(root/'greedy.so')).rankset
    P,I=ct.c_void_p,ct.c_int
    fn.argtypes=[P,I,I,I,P,I,P,I,P,I,P]
    fn.restype=None
    for i in range(n):
        candidates=np.flatnonzero(mat[i]>tau).tolist()
        if mode:
            cnt=int(x[:,i].sum())
            b=sum(v*math.log2(v/m) for v in (cnt,m-cnt) if v)
            best=b-.5*math.log2(m+1)
            limit=int(math.log2(-2*best))
        else:
            limit=math.ceil(math.log2((m+1)*math.log2(math.e*(m+1)/2)))
            best=-np.inf
        parents=[]
        while len(parents)<limit and candidates:
            cand=np.array(list(set(candidates)-set(parents)) if mode else candidates,dtype=np.int32)
            prefix=np.array(parents,dtype=np.int32)
            values=np.empty(len(cand))
            fn(data.ctypes.data,n,m,i,prefix.ctypes.data,len(prefix),cand.ctypes.data,len(cand),lf.ctypes.data,mode,values.ctypes.data)
            j=values.argmax()
            if values[j]<=best:break
            best=values[j]
            parents.append(int(cand[j]))
            candidates.remove(int(cand[j]))
        h[parents,i]=1
    return h
def run(t):
    d=folder(t)
    if not (d/'input.npz').exists():return
    f=np.load(d/'input.npz')
    x=f['S'].astype(float)
    for k,calc in [('K-Lifts',lambda:lifts(x,f['seeds'],np.count_nonzero(f['prob'])//2)),('TWIND',lambda:greedy(x,0)),('SIDN',lambda:sidn(x.astype(np.uint8))),('TENDS',lambda:greedy(x,1))]:
        path=d/(k+'.npz')
        if path.exists():continue
        ts=time.time()
        h=calc()
        np.savez_compressed(path,edges=h)
        print(d,k,h.sum(),time.time()-ts,flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(int(sys.argv[1])) as pool:
        pool.map(run,[t for t in jobs() if t[0]=='code'],chunksize=1)
