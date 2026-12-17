"""Compare starting and final policies on the same independent deals per opponent."""
import torch
import numpy as np
from league_eval import measure,load,ROOT,ANCHOR,append,summarize,test,load_model

torch.set_num_threads(1)
before,after = load(ANCHOR),load(ROOT/'main'/'512.pt')
for j,(name,rival) in enumerate([('hybrid',load('hybrid/best.pt')),('shove','tight')]):
    seed = 6000550+50000*j
    a,b = [measure(net,rival,15000,seed) for net in (before,after)]
    for label,x in [('start',a),('final',b)]:
        append(ROOT/'transfer.csv',dict(rival=name,agent=label,**summarize(x)))
    diff = (b-a).mean(0)*1000
    append(ROOT/'change.csv',dict(rival=name,seed=seed,hands_each=b.size,mbb=diff.mean(),
                                   ci=1.96*diff.std(ddof=1)/np.sqrt(len(diff))))

mid = load_model(ROOT/'main',256)
for i,(label,rival) in enumerate([('hybrid',load('hybrid/best.pt')),('shove','tight'),
                                  ('start',before),('final',after)]):
    test('midpoint.csv','main',256,label,mid,rival,15000,6000550+i*50000)
