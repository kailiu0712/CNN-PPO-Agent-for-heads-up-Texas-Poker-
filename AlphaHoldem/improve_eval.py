"""Evaluate the fixed final step only. Share deal blocks within a replication."""
import csv
import time
import numpy as np
import torch
from improve import ROOT, SEEDS, ARMS, STEPS
from league import append
from league_eval import load,measure,summarize


def check(name,net,label,opp,seed,rep,pairs=4096):
    path = ROOT/f'{name}_{rep}_vs_{label}.npy'
    if path.exists():
        return
    bb = measure(net,opp,pairs,seed)
    np.save(path,bb)
    append(ROOT/'scores.csv',dict(agent=name,rep=rep,opponent=label,seed=seed,**summarize(bb)))
    print(name,rep,label,round(1000*bb.mean()),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    base = load(ROOT/'imitation.pt')
    rivals = {'imitation':base,'hybrid':load('hybrid/best.pt'),
              'midpoint':load('study/main/256.pt'),'shove':'tight'}
    deadline = time.monotonic()+3600
    for rep in SEEDS:
        for name in ('imitation',*ARMS):
            if name=='imitation':
                agent = base
            else:
                folder = ROOT/f'{name}_{rep}'
                while not (folder/'done').exists():
                    if time.monotonic()>deadline:
                        raise TimeoutError(folder)
                    time.sleep(3)
                agent = load(folder/f'{STEPS}.pt')
            for j,(label,opp) in enumerate(rivals.items()):
                if name==label:
                    continue
                check(name,agent,label,opp,10000000+rep*10000+j*10000,rep)
        scratch = load(ROOT/f'scratch_{rep}'/f'{STEPS}.pt')
        for j,name in enumerate(['teacher','warm_rl']):
            check(name,load(ROOT/f'{name}_{rep}'/f'{STEPS}.pt'),'scratch',scratch,30000000+rep*10000+j*10000,rep)
