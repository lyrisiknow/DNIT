from train import *
def run_long(t,cap=10000,output=None):
    d=folder(t)
    src=d
    if output is not None:
        d=output/src.name
        d.mkdir(exist_ok=True)
    path=d/'ComInfLong.npz'
    if path.exists():return
    ck=d/'adam.pt'
    f=np.load(src/'input.npz')
    x,c=f['S'].astype(float),f['C']
    mask=prune(x,c)
    model=models[0](len(c),x,c,.1,.001,mask.astype(float))
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=1e-5)
    hist=[]
    best=float('inf')
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        hist,chosen,best,theta=state['hist'],state['chosen'],state['best'],state['theta']
        model.A_param.data.copy_(state['current'])
        opt.load_state_dict(state['opt'])
    for j in range(len(hist),cap):
        opt.zero_grad()
        loss=model()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        v=loss.item()
        assert np.isfinite(v)
        hist.append(v)
        if v<best-1e-5:
            best=v
            chosen=j
            theta=model.A_param.detach().clone()
        elif j-chosen>=100:break
        if j==99:
            with torch.no_grad():
                cur=model.A_param.detach().clone()
                model.A_param.copy_(theta)
                assert np.allclose(model._get_prob_matrix().numpy()*mask,np.load(src/'ComInf.npz')['A'])
                model.A_param.copy_(cur)
        if (j+1)%100==0:
            torch.save(dict(hist=hist,chosen=chosen,best=best,theta=theta,current=model.A_param.detach(),opt=opt.state_dict()),d/'ck.tmp')
            (d/'ck.tmp').replace(ck)
            print(d,j+1,best,flush=True)
    with torch.no_grad():
        model.A_param.copy_(theta)
        a=model._get_prob_matrix().numpy()*mask
    np.savez_compressed(d/'long.tmp.npz',A=a,mask=mask,loss=hist,chosen=chosen+1)
    (d/'long.tmp.npz').rename(path)
    print('finished',d,len(hist),chosen+1,flush=True)
if __name__=='__main__':
    torch.optim.AdamW([nn.Parameter(torch.zeros(1))])
    with get_context('fork').Pool(5) as pool:pool.map(run_long,[('code',1000,1500,i) for i in range(5)])
