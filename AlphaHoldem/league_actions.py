"""Exact preflop probabilities over every two-card deal at fixed histories."""
from itertools import combinations
import numpy as np
import torch
from game import Table
from league import load_model,append
from league_eval import ROOT


@torch.inference_mode()
def profile():
    torch.set_num_threads(1)
    holes = np.array(list(combinations(range(52),2)))
    # Other cards are never observed at the three preflop decisions.
    for step in range(0,513,32):
        model = load_model(ROOT/'main',step)
        for label,action in [('button',None),('vs_min_raise',3),('vs_jam',8)]:
            t = Table(np.pad(holes,((0,0),(0,7)),constant_values=-1))
            if action:
                t.deals[:,2:4] = holes
                t.step(np.full(len(holes),action),*t.options())
            obs = tuple(map(torch.from_numpy,t.observe(t.options()[0])))
            p = model(*obs)[0].double().softmax(1).mean(0).numpy()*100
            append(ROOT/'actions.csv',dict(step=step,state=label,fold=p[0],call=p[2],
                raise_half=p[3],larger=p[4:8].sum(),jam=p[8]))


if __name__=='__main__':
    profile()
