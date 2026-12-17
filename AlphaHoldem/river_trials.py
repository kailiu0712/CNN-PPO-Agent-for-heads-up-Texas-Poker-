"""Predefined River 256 replication and equal-weight trailing checkpoint average."""
from pathlib import Path
import torch
from league import train

ROOT=Path('river_trials')
BASE='study/main/256.pt'
SEEDS=(1103,1297,1481,1669,1873,2063,2251,2447)
STEPS=128
TRAIL=(64,80,96,112,128)
EVAL=(0,32,64,96,128)


def mean_weights(paths,output):
    states=[torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    assert len(states)>0
    state={k:torch.stack([s[k].double() for s in states]).mean(0).float() for k in states[0]}
    assert all(torch.isfinite(v).all() for v in state.values())
    torch.save(state,output)


if __name__=='__main__':
    for seed in SEEDS:
        path=ROOT/str(seed)
        train(path,steps=STEPS,pairs=384,batch=2048,updates=1,seed=seed,init=BASE,lr=.00005,
              save=16,threads=1,teacher=BASE,mixed=True,anchor_kl=.08)
        mean_weights([path/f'{s}.pt' for s in TRAIL],path/'trail.pt')
    mean_weights([ROOT/str(s)/'trail.pt' for s in SEEDS],ROOT/'River256_avg.pt')
