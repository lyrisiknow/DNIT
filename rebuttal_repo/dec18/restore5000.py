"""Materialize the 5000-step selections, preserving the original checkpoint files."""
from train import base,torch,job,np,digest,os
for i in range(10):
    d=base/'runs'/f'lfr_{i}_2500_0'
    for old,new in [('long','post5000'),('random','random5000')]:
        src=base/'snapshots5000'/f'{d.name}_{old}.pt'
        state=torch.load(src,map_location='cpu',weights_only=True)
        assert state['sha']==digest(d/'inputs.npz')
        assert len(state['hist'])==5001 and min(state['hist'])==state['best']
        with np.load(d/(old+'.npz')) as f:
            np.testing.assert_array_equal(state['hist'],f['loss'][:5001])
            if not (d/(new+'.npz')).exists():
                os.link(src,d/(new+'.pt'))
                job(('lfr',i,2500,0,new))
            with np.load(d/(new+'.npz')) as g:
                np.testing.assert_array_equal(g['loss'],state['hist'])
                for key in ('sha','chosen','freq','ipw'):
                    np.testing.assert_array_equal(f[key],g[key])
                assert np.isfinite(g['A']).all()
