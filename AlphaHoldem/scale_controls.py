"""Separate the effects of imitation and pressure from model width."""
import torch
from scale_runs import run, root

for name,init,pressure in [('hybrid','hybrid/initial.pt',0), ('scratch',None,0),
                           ('extended','extended/initial.pt',2),('no_pressure','extended/initial.pt',0)]:
    seed = 42 if name in ('hybrid','scratch') else 123
    run(name,seed,1,steps=60,pairs=512,init=init,pressure=pressure,lr=.00005)
    if name in ('hybrid','extended'):
        a,b = [torch.load(p,weights_only=True) for p in (root/name/'last.pt',name+'/last.pt')]
        assert all(torch.equal(a[k],b[k]) for k in a)
        print(name,'exact replay',flush=True)
