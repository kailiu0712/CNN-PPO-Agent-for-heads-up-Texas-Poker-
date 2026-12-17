"""Independent test-deal blocks for each training seed, paired to the baseline."""
import numpy as np
import torch
from river_trials import ROOT, BASE, SEEDS
from river_eval import wait
from scenarios import simulate
from game import deal
from evaluate import load
from league import append

if __name__=='__main__':
    torch.set_num_threads(1)
    base=load(BASE)
    for i,seed in enumerate(SEEDS):
        ckpt=ROOT/str(seed)/'trail.pt'
        wait(ckpt)
        net=load(ckpt)
        for k,name in enumerate(['Tight','Loose','Bluff']):
            dest=ROOT/str(seed)/(name+'.npy')
            if dest.exists():
                continue
            rs=63100000+100000*i+5000*k
            deals=deal(np.random.default_rng(rs),1536)
            a,b=[simulate(m,deals,name,rs+2000)[0] for m in (net,base)]
            np.save(dest,np.stack([a,b]))
            append(ROOT/'panel.csv',dict(run=seed,style=name,deal_seed=rs,hands_each=2*len(a),
                        trail=1000*a.mean(),original=1000*b.mean(),change=1000*(a-b).mean()))
        print('panel',seed,flush=True)
