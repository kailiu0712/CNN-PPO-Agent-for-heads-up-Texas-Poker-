"""Independent direct validation and previously unseen probabilistic opponents."""
import torch
import numpy as np
from league_eval import load, measure, summarize, append
from improve import ROOT, STEPS, SEEDS
from game import deal
from scenarios import simulate


if __name__=='__main__':
    torch.set_num_threads(1)
    base = load(ROOT/'imitation.pt')
    for rep in SEEDS:
        agents={'imitation':base,'midpoint':load('study/main/256.pt')}
        for arm in ('warm_rl','diverse','post'):
            agents[arm]=load(ROOT/f'{arm}_{rep}'/f'{STEPS}.pt')
        # Independent deals per replication. Pair the board stream across policies.
        seed = 50000000+rep*100000
        for name,agent in agents.items():
            if name=='imitation':
                continue
            out=ROOT/f'confirm_{name}_{rep}.npy'
            if out.exists():
                continue
            bb=measure(agent,base,12500,seed)
            np.save(out,bb)
            append(ROOT/'confirm.csv',dict(agent=name,rep=rep,seed=seed,**summarize(bb)))
            print(rep,name,round(bb.mean()*1000),flush=True)
        for j,style in enumerate(['Tight','Loose','Bluff']):
            rng = np.random.default_rng(seed+20000+10000*j)
            deals=deal(rng,3000)
            for name,agent in agents.items():
                out=ROOT/f'{style}_{name}_{rep}.npy'
                if out.exists():
                    continue
                scores,_=simulate(agent,deals,style,seed+80000+j)
                np.save(out,scores)
                print(rep,style,name,round(scores.mean()*1000),flush=True)
