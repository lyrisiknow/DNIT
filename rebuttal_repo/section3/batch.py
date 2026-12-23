import numpy as np
import ctypes as ct
from pathlib import Path
import math

def cached_score(s,sidn):
    m,n=s.shape
    data=np.zeros((n,(m+63)//64),np.uint64)
    packed=np.packbits(s.T,axis=1,bitorder='little')
    data.view(np.uint8)[:,:packed.shape[1]]=packed
    lf=np.array([math.lgamma(i+1) for i in range(m+2)])
    out=np.empty(n)
    fn=ct.CDLL(str(Path(__file__).with_name('kernel.so'))).scores
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_bool,ct.c_void_p]
    fn.restype=None
    prev=None
    def score(target,parents):
        nonlocal prev
        key=(target,len(parents))
        # Each original greedy sweep keeps its prefix fixed until it adds a parent.
        if key!=prev:
            prefix=np.asarray(parents[:-1],dtype=np.int32)
            fn(data.ctypes.data,n,m,target,prefix.ctypes.data,len(prefix),lf.ctypes.data,sidn,out.ctypes.data)
            prev=key
        return out[parents[-1]]
    return score

def make_score(s,lf):
    score=cached_score(s,False)
    return lambda S,i,parents:score(i,parents)
