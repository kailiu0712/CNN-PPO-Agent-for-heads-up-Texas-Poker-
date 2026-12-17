"""Widen the pre-Extended checkpoint while preserving its initial predictions."""
import torch
import numpy as np
from model import Policy
from game import Table, deal
from evaluate import load
from scale_runs import run, root
from scale_eval import score, record, wait_for


@torch.no_grad()
def expand(net,w):
    # Replicate hidden units. Split each outgoing weight unevenly across
    # its replicas to break gradient symmetry without changing the sum.
    new = Policy(w)
    for key,param in new.state_dict().items():
        old = net.state_dict()[key]
        if old.shape==param.shape:
            param.copy_(old)
        elif old.ndim==1 or old.shape[1]==param.shape[1]:
            param.copy_(old.repeat_interleave(w,0))
        else:
            if old.shape[0]!=param.shape[0]:
                old = old.repeat_interleave(w,0)
            shares = torch.rand(*old.shape,w)+.5
            shares /= shares.sum(-1,keepdim=True)
            param.copy_((old.unsqueeze(-1)*shares).flatten(1))
    return new


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(919)
    orig = load('extended/initial.pt')
    wide = expand(orig,4)
    rng = np.random.default_rng(919)
    t = Table(deal(rng,1024))
    while len(t.live):
        m,sizes = t.options()
        obs = tuple(map(torch.from_numpy,t.observe(m)))
        with torch.no_grad():
            a,b = orig(*obs)
            x,y = wide(*obs)
            torch.testing.assert_close(a.softmax(1),x.softmax(1),rtol=1e-4,atol=1e-5)
            torch.testing.assert_close(b,y,rtol=1e-4,atol=1e-5)
        t.step((rng.random(m.shape)*m).argmax(1),m,sizes)
    print('Initial outputs matched',flush=True)
    torch.save(wide.state_dict(),root/'wide_init.pt')
    wait_for(root/'no_pressure')
    run('wide_extended',123,4,steps=60,pairs=512,init=root/'wide_init.pt',pressure=2,lr=.00005)
    new = load(root/'wide_extended'/'last.pt')
    base = load('extended/last.pt')
    for label,agent,rival in [('wide_vs_original',new,base),
                              ('wide_vs_hybrid',new,load('hybrid/best.pt')),
                              ('original_vs_hybrid',base,load('hybrid/best.pt')),
                              ('wide_vs_tight',new,'tight'),('original_vs_tight',base,'tight'),
                              ('no_pressure_vs_tight',load(root/'no_pressure'/'last.pt'),'tight')]:
        s = score(agent,rival,873210,n=15000)
        np.save(root/(label+'.npy'),s)
        record(root/'transfer.csv',dict(match=label,hands=len(s)*2,bb=s.mean(),
                                         ci95=1.96*s.std(ddof=1)/np.sqrt(len(s))))
