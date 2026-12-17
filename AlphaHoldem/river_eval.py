"""Common deal sets across training seeds. Standalone holdout for the merged network."""
import time
from pathlib import Path
import numpy as np
import torch
from league_eval import load,measure,append,summarize
from river_trials import ROOT,SEEDS,EVAL,BASE
from scenarios import simulate
from game import deal


def wait(path):
    deadline=time.monotonic()+5400
    while not path.exists() or time.time()-path.stat().st_mtime<2:
        if time.monotonic()>deadline:
            raise TimeoutError(path)
        time.sleep(3)


def paired(name,a,b):
    d=(a-b)*1000
    append(ROOT/'paired.csv',dict(opponent=name,hands_each=2*len(d),baseline=1000*b.mean(),
            merged=1000*a.mean(),delta=d.mean(),halfwidth=1.96*d.std(ddof=1)/np.sqrt(len(d))))


def curves():
    anchor=load(BASE)
    rivals=[('River 256',anchor),('Hybrid',load('hybrid/best.pt')),('Tight shove','tight')]
    for i,s in enumerate(SEEDS):
        for step in (*EVAL,'trail'):
            if step==0 and i>0:
                continue
            checkpoint=ROOT/str(s)/f'{step}.pt'
            wait(checkpoint)
            agent=load(checkpoint)
            for j,(name,rival) in enumerate(rivals):
                out=ROOT/'eval'/f'{s}_{step}_{j}.npy'
                if out.exists():
                    continue
                seed=5765000+j*10000
                bb=measure(agent,rival,1536,seed)
                np.save(out,bb)
                append(ROOT/'scores.csv',dict(run=s,step=step,rival=name,seed=seed,**summarize(bb)))
            print('tested',s,step,flush=True)


def holdout():
    wait(ROOT/'River256_avg.pt')
    merged,base=load(ROOT/'River256_avg.pt'),load(BASE)
    for j,(name,rival,n) in enumerate([('River 256',base,50000),('Hybrid',load('hybrid/best.pt'),12000),
                                      ('Tight shove','tight',12000),('Imitation',load('warm.pt'),12000)]):
        seed=42580000+100000*j
        a=measure(merged,rival,n,seed)
        np.save(ROOT/'eval'/f'holdout_{j}.npy',a)
        append(ROOT/'holdout.csv',dict(rival=name,seed=seed,**summarize(a)))
        if j:
            b=measure(base,rival,n,seed)
            paired(name,a.mean(0),b.mean(0))
        print('confirmed',name,flush=True)
    changes=[]
    for j,name in enumerate(['Tight','Loose','Bluff']):
        seed=47800000+100000*j
        deals=deal(np.random.default_rng(seed),6000)
        a,b=[simulate(net,deals,name,seed+50000)[0] for net in [merged,base]]
        np.save(ROOT/'eval'/f'style_{name}.npy',np.stack([a,b]))
        paired(name,a,b)
        changes.append(a-b)
        print('confirmed',name,flush=True)
    d=np.array(changes)*1000
    print('field delta',d.mean(),1.96*np.linalg.norm(d.std(1,ddof=1))/3/np.sqrt(d.shape[1]))


if __name__=='__main__':
    torch.set_num_threads(1)
    (ROOT/'eval').mkdir(exist_ok=True)
    curves()
    if not (ROOT/'confirmed').exists():
        holdout()
        (ROOT/'confirmed').touch()
