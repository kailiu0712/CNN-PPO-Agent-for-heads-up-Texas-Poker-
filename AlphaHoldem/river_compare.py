"""Assess smoothing by comparing the within-seed trailing policy against its endpoint."""
import numpy as np
import torch
from river_trials import ROOT, SEEDS, STEPS
from league_eval import load,measure,append,summarize
from river_eval import wait


if __name__=='__main__':
    torch.set_num_threads(1)
    for i,seed in enumerate(SEEDS):
        folder=ROOT/str(seed)
        dest=folder/'vs_endpoint.npy'
        if dest.exists():
            continue
        wait(folder/'trail.pt')
        a,b=[load(folder/n) for n in ('trail.pt',f'{STEPS}.pt')]
        deal_seed=67000000+i*100000
        scores=measure(a,b,4096,deal_seed)
        np.save(dest,scores)
        append(ROOT/'vs_endpoint.csv',dict(run=seed,seed=deal_seed,**summarize(scores)))
        print('endpoint',seed,flush=True)
