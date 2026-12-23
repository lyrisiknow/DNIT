import ctypes as ct
import numpy as np
from pathlib import Path
def make_score(s,lf):
    lib=ct.CDLL(str(Path(__file__).with_name('score.so')))
    fn=lib.score
    fn.restype=ct.c_double
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    x=np.ascontiguousarray(s.T,dtype=np.uint8)
    t=np.array(lf,dtype=float)
    par=(ct.c_int*20)()
    def score(S,i,parents):
        assert S is s and 0<len(parents)<=20
        par[:len(parents)]=parents
        return fn(x.ctypes.data,len(s),i,len(parents),par,t.ctypes.data)
    return score
