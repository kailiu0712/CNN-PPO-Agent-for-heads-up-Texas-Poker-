"""Fixed opponents, paired deals and a fresh final tournament."""
import csv
from itertools import combinations
from pathlib import Path
import time
import numpy as np
import torch
from ablations import variants
from evaluate import load
from league import load_model,append
from play import match

ROOT = Path('study')
ANCHOR = 'scale/wide_extended/last.pt'


def measure(agent,rival,pairs,seed):
    scores = []
    for i in range(0,pairs,1024):
        score,_ = match(agent,rival,min(1024,pairs-i),np.random.default_rng(seed+i),
                        individual=True)
        scores.append(score)
    return np.concatenate(scores,axis=1)


def summarize(bb):
    y = bb.mean(0)*1000
    w = (bb>0).mean(0)*100
    def ci(x):
        return 1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(hands=bb.size,mbb=y.mean(),ci=ci(y),win=w.mean(),win_ci=ci(w),
                tie=100*(bb==0).mean())


def test(path,name,step,rival,agent,opponent,pairs,seed):
    dest = ROOT/path
    if dest.exists():
        with dest.open() as f:
            if any((r['agent'],r['step'],r['rival'])==(name,str(step),rival) for r in csv.DictReader(f)):
                return
    bb = measure(agent,opponent,pairs,seed)
    row = dict(agent=name,step=step,rival=rival,seed=seed,**summarize(bb))
    append(dest,row)
    print(name,step,rival,round(row['mbb'],1),round(row['win'],2),flush=True)


def ready(name,step):
    folder = ROOT/name
    # Avoid reading a checkpoint that is still being serialized.
    return (folder/'done').exists() or ((folder/f'{step}.pt').exists() and
                time.time()-(folder/f'{step}.pt').stat().st_mtime>3)


def main():
    torch.set_num_threads(1)
    frozen = {'start':load(ANCHOR),'hybrid':load('hybrid/best.pt'),'shove':'tight'}
    jobs = [('main',step) for step in range(0,513,32)]
    jobs += [(v,step) for v in variants for step in range(0,161,40)]
    deadline = time.monotonic()+7200
    while jobs:
        if time.monotonic()>deadline:
            raise TimeoutError(jobs)
        for name,step in list(jobs):
            if not ready(name,step):
                continue
            agent = load_model(ROOT/name,step)
            for label,rival in frozen.items():
                if name!='main' and label!='start':
                    continue
                test('curves.csv',name,step,label,agent,rival,2048,522151)
            jobs.remove((name,step))
            if name=='main' and step==512:
                for j,(label,rival) in enumerate(frozen.items()):
                    test('final.csv',name,step,label,agent,rival,10000,3847300+40000*j)
            if name!='main' and step==160:
                for v in variants:
                    if v==name:
                        break
                    if not ready(v,160):
                        continue
                    test('tournament.csv',v,160,name,load_model(ROOT/v,160),agent,4096,
                         880000+list(combinations(variants,2)).index((v,name))*10000)
        if jobs:
            time.sleep(5)
    # Complete any missed pairs if non-sequential jobs were supplied.
    for j,(a,b) in enumerate(combinations(variants,2)):
        test('tournament.csv',a,160,b,load_model(ROOT/a,160),load_model(ROOT/b,160),
             4096,880000+j*10000)


if __name__=='__main__':
    main()
