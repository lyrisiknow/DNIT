from compare import *
for i in range(4):
    s=np.random.default_rng(i).integers(2,size=(150,32),dtype=np.uint8)
    assert np.array_equal(sidn(s),sidn(s,False))
    assert np.array_equal(p0.twind(s,'native'),p0.twind(s,False))
    print('PASS',i)
for r in range(4):
    folder=base/'runs'/f'medium_00_{r}'
    with np.load(folder/'inputs.npz') as f:s=f['S']
    ref=p0.functions('baseline/TWIND.py',['fast_score'])
    test=batch.cached_score(s,False)
    for k in (1,2,4,8,12,15):
        for cand in (70,100,333,999):
            parents=list(range(1,k))+[cand]
            np.testing.assert_allclose(test(0,parents),ref['fast_score'](s,0,parents),rtol=1e-12)
    assert np.array_equal(sidn(s[:,:25]),sidn(s[:,:25],False))
    print('PASS: 24 TWIND scores and 25-node SIDN reference',folder.name)
