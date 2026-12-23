from score import *
for i in range(5):
    d=here.parent/'r1_extra/runs'/f'code_1000_1500_{i}'
    s,l=[np.load(d/(key+'.npz')) for key in ['ComInf','ComInfLong']]
    print(i,np.max(abs(s['loss']-l['loss'][:100])),np.array_equal(s['mask'],l['mask']))
