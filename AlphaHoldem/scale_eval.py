"""Evaluate fixed checkpoints, with no training or pool selection on test deals."""
import csv
import time
import numpy as np
import torch
from evaluate import load
from play import match
from scale_runs import root, seeds, widths


def score(a,b,seed,n=5000):
    # Independent RNG per block keeps deals paired across model comparisons.
    return np.concatenate([match(a,b,min(n-i,1250),np.random.default_rng(seed+i))[0]
                           for i in range(0,n,1250)])


def record(path, row):
    new = not path.exists()
    with path.open('a',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row,flush=True)


@torch.no_grad()
def test_critic(net, data):
    c,h,m,_,_,_,target = data
    v = torch.cat([net(c[i:i+512],h[i:i+512],m[i:i+512])[1] for i in range(0,len(c),512)])
    return float((v-target).square().mean()),float(target.square().mean())


def wait_for(folder):
    deadline = time.time()+1800
    while not (folder/'done').exists():
        if time.time()>deadline:
            raise TimeoutError(folder)
        time.sleep(5)


def battle(name,other,a,b,seed):
    dest = root/f'{name}_vs_{other}.npy'
    if dest.exists():
        return
    y = score(a,b,seed)
    np.save(dest,y)
    record(root/'matches.csv',dict(agent=name,rival=other,hands=len(y)*2,
        bb=y.mean(),ci95=y.std(ddof=1)*1.96/np.sqrt(len(y))))


if __name__=='__main__':
    torch.set_num_threads(2)
    ref = load('extended/last.pt')
    warm = load('warm.pt')
    fixed = match(ref,warm,2048,np.random.default_rng(823719),True)[1]
    wild = match(load('pure/initial.pt'),load('pure/initial.pt'),2048,np.random.default_rng(823720),True)[1]
    for s in seeds:
        for w in widths:
            name = f'w{w}_{s}'
            folder = root/name
            wait_for(folder)
            for step in [0,60,120]:
                net = load(folder/('initial.pt' if not step else f'step{step}.pt'))
                x,z = test_critic(net,fixed)
                y,t = test_critic(net,wild)
                record(root/'validation.csv',dict(name=name,step=step,params=sum(p.numel() for p in net.parameters()),
                        ref_mse=x,ref_zero=z,random_mse=y,random_zero=t))
                if step:
                    battle(f'{name}_{step}','extended',net,ref,120000+s*100)
            if w>1:
                battle(name,'small',net,load(root/f'w1_{s}'/'last.pt'),220000+s*100)
            battle(name,'halfway',net,load(folder/'step60.pt'),320000+s*100)
    for name in ['hybrid','scratch','extended','no_pressure']:
        wait_for(root/name)
    for name,other in [('hybrid','scratch'),('extended','no_pressure')]:
        battle(name,other,load(root/name/'last.pt'),load(root/other/'last.pt'),812345)
