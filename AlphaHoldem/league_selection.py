"""Evaluate the pool winner separately from the predetermined final iteration."""
import json
import torch
from league_eval import ROOT,load,test,ANCHOR

torch.set_num_threads(1)
folder = ROOT/'main'
step = json.loads((folder/'pool.json').read_text())[0][1]
best = load(folder/'elo_best.pt')
for j,(label,opponent) in enumerate([('start',load(ANCHOR)),('hybrid',load('hybrid/best.pt')),
                                      ('shove','tight'),('final',load(folder/'512.pt'))]):
    test('selection.csv','elo_best',step,label,best,opponent,10000,3847300+40000*j)
