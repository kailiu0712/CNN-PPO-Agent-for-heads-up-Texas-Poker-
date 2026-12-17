"""Check policy lag on independent archived-policy deals and confirm head-to-head profit."""
import time
import torch
import numpy as np
from league_eval import ROOT,ready,load_model,measure,summarize,append,load,ANCHOR
from play import match


def wait(name,step):
    until = time.monotonic()+5400
    while not ready(name,step):
        if time.monotonic()>until:
            raise TimeoutError(name)
        time.sleep(5)


@torch.inference_mode()
def lag_check(name,end,interval):
    folder = ROOT/name
    current = load_model(folder,end)
    for stamp in range(end,-1,-interval):
        old = load_model(folder,stamp)
        _,data = match(old,old,2048,np.random.default_rng(928520+stamp),True,
                       clip_value=name not in ['ppo','dual'])
        c,h,m,a,lp,adv,_ = data
        probs = torch.cat([current(c[i:i+512],h[i:i+512],m[i:i+512])[0].log_softmax(1)
                           for i in range(0,len(c),512)])
        ratio = (probs.gather(1,a[:,None]).flatten()-lp).exp()
        append(ROOT/'lag.csv',dict(agent=name,lag=end-stamp,decisions=len(a),
            outside_pct=100*((ratio-1).abs()>.2).double().mean().item(),
            cap_pct=100*((ratio>3)&(adv<0)).double().mean().item(),
            max_ratio=ratio.max().item()))


if __name__=='__main__':
    torch.set_num_threads(1)
    wait('dual',160)
    for j in range(0,161,40):
        a,b = [load_model(ROOT/n,j).state_dict() for n in ['ppo','dual']]
        append(ROOT/'identity.csv',dict(step=j,max_abs_difference=max(
            (a[k]-b[k]).abs().max().item() for k in a)))
    lag_check('ppo',160,40)
    lag_check('trinal',160,40)
    wait('main',512)
    lag_check('main',512,128)
    ref = load(ANCHOR)
    net = load_model(ROOT/'main',512)
    y = measure(net,ref,50000,7000301)
    append(ROOT/'confirmation.csv',dict(agent='main',step=512,rival='start',seed=7000301,**summarize(y)))
    np.save(ROOT/'confirmation.npy',y)
    print('Confirmation',summarize(y),flush=True)
