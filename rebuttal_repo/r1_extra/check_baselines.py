from baselines import *
import ast,itertools
from compare import p0
def funcs(file,names):
    p=root.parent.parent/'DNIT'/file
    t=ast.parse(p.read_text())
    t.body=[z for z in t.body if isinstance(z,ast.FunctionDef) and z.name in names]
    ns=dict(np=np,nx=nx,math=math,itertools=itertools,tqdm=lambda x:x)
    exec(compile(t,str(p),'exec'),ns)
    return ns
class Means:
    def __init__(self,**kwargs):pass
    def fit(self,x):
        self.labels_=np.array(x.ravel()>two_means(x.ravel()),int)
        self.cluster_centers_=np.array([0,1])
        return self
api=funcs('baseline/TENDS.py',['calculate_probability','calculate_mi_component','calculate_imi','calculate_delta','check_upper_bound','calculate_g_score','tends_algorithm'])
api['KMeans']=Means
k=funcs('baseline/k_lifts_process.py',['estimate_lifts','k_lifts_algorithm'])
for i in range(3):
    f=np.load(f'runs/code_1000_1000_{i}/input.npz')
    x=f['S'][:80,:20].astype(float)
    seeds=np.arange(len(x))%20
    obs=[({int(a)},set(np.flatnonzero(row))) for a,row in zip(seeds,x)]
    lift=k['estimate_lifts'](range(20),obs)
    assert set(zip(*np.where(lifts(x,seeds,30))))==k['k_lifts_algorithm'](range(20),lift,30)
    assert np.array_equal(greedy(x,0),p0.twind(x,False))
    assert np.array_equal(sidn(x.astype(np.uint8)),sidn(x.astype(np.uint8),False))
    h=greedy(x,1)
    ref=api['tends_algorithm'](20,x)
    print(i,len(ref),len(set(zip(*np.where(h)))^ref))
    print("TENDS differing edges",set(zip(*np.where(h)))^ref)
print('PASS TWIND, SIDN, K-Lifts. TENDS differences above (same 1D clustering) on three subsets')
