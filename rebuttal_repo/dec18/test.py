from train import *
import tempfile
with tempfile.TemporaryDirectory() as td:
    d=Path(td)
    f=np.load(root/'section3/runs/small_00_0/inputs.npz')
    x,c,mask=[f[k] for k in ('S','C','mask')]
    def fresh():return ci.LatentSeedInferenceIC(len(c),x,c,.1,.001,mask)
    a,b=fresh(),fresh()
    for tag,stage,steps in [('stage1','stage1',50),('long','stage2',350)]:
        if stage=='stage2':
            for z in [a,b]:z.freeze_seeds_and_compute_ipw()
        ci._optimize_stage(a,steps,.01,100,1e-5,stage,False)
        h=optimize(b,tag,steps,d,'test')
        assert torch.equal(a.A_param,b.A_param) and h==a.history[stage]
        print('identical',stage,len(h)-1)
    assert (d/'long.pt').exists()
    h=optimize(b,'long',350,d,'test')
    assert torch.equal(a.A_param,b.A_param) and h==a.history['stage2']
    print('identical restart')
