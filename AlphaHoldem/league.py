"""Pipelined CPU self-play with a bounded replay buffer and frozen actors."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from model import Policy
from play import match


class Replay:
    def __init__(self, history, seed):
        self.items = deque(maxlen=history+1)
        self.rng = np.random.default_rng(seed)

    def push(self, step, data):
        self.items.append((step,data))

    def sample(self, size):
        # Uniform over decisions in preceding rollouts for half the batch.
        step, fresh = self.items[-1]
        old = list(self.items)[:-1]
        n = size//2 if old else 0
        chunks = []
        ages = []
        if n:
            ends = np.cumsum([len(d[0]) for _,d in old])
            idx = self.rng.choice(ends[-1],n,replace=n>ends[-1])
            for k,(stamp,data) in enumerate(old):
                start = ends[k-1] if k else 0
                take = idx[(idx>=start)&(idx<ends[k])]-start
                if len(take):
                    chunks.append(tuple(x[take] for x in data))
                    ages.extend([step-stamp]*len(take))
        idx = self.rng.choice(len(fresh[0]),size-n,replace=size-n>len(fresh[0]))
        chunks.append(tuple(x[idx] for x in fresh))
        return tuple(torch.cat(xs) for xs in zip(*chunks)),n,sum(ages)/max(1,n)


def objective(ratio,adv,kind):
    bound = torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
    if kind!='ppo':
        bound = torch.where(adv<0,torch.maximum(bound,3*adv),bound)
    return -bound.mean()


def learn(net,opt,batch,kind,anchor=None,penalty=0.):
    c,h,m,a,old,adv,y = batch
    adv = adv.float()/adv.float().std(unbiased=False).clamp_min(.01)
    logits,v = net(c,h,m)
    lp = logits.log_softmax(1)
    diff = lp.gather(1,a[:,None]).flatten()-old
    ratio = diff.exp()
    entropy = -(lp.exp()*lp).sum(1).mean()
    value = (v-y.float()).square().mean()
    actor = objective(ratio,adv,kind)
    loss = actor+.5*value-.005*entropy
    if anchor is not None:
        with torch.no_grad():
            ref = anchor(c,h,m)[0].log_softmax(1)
        divergence = (lp.exp()*(lp-ref)).sum(1).mean()
        loss = loss + penalty*divergence
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        stats = [loss,actor,value,entropy,y.square().mean(),(ratio-1-diff).mean(),
                 ((ratio-1).abs()>.2).float().mean(),((ratio>3)&(adv<0)).float().mean()]
        return [x.item() for x in stats]+([divergence.item()] if anchor is not None else [])


def append(path,row):
    new = not path.exists()
    with path.open('a',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def make_model(state):
    if state=='full':
        return Policy(4)
    from representations import alternative
    return alternative(state)


def load_model(folder,step):
    folder = Path(folder)
    cfg = json.loads((folder/'config.json').read_text())
    net = make_model(cfg['state'])
    net.load_state_dict(torch.load(folder/f'{step}.pt',weights_only=True))
    return net.eval()


def train(folder,steps=512,pairs=640,batch=2048,updates=2,history=8,seed=2026,
          state='full',kind='trinal',init='scale/wide_extended/last.pt',lr=.00005,
          save=32,threads=2,teacher=None,post=False,diverse=False,anchor_kl=0.,mixed=False):
    config = locals().copy()
    out = Path(folder)
    if (out/'done').exists():
        return
    if pairs%32 or min(pairs,batch,updates,steps,save)<1 or history<0:
        raise ValueError('Require positive counts, pairs multiple of 32 and nonnegative history')
    out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(config,indent=2,default=str))
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    net = make_model(state)
    if init:
        net.load_state_dict(torch.load(init,weights_only=True))
    opt = torch.optim.Adam(net.parameters(),lr=lr)
    replay = Replay(history,seed+1)
    rng = np.random.default_rng(seed)
    rating = 1000.
    pool = [[rating,0,deepcopy(net).eval()]]
    anchor = pool[0][2] if anchor_kl else None
    if teacher:
        from evaluate import load
        mentor = [1000.,-1,load(teacher)]
    torch.save(net.state_dict(),out/'0.pt')
    total = 0
    start = time.perf_counter()
    print(out,'parameters',sum(p.numel() for p in net.parameters()),flush=True)
    with ThreadPoolExecutor(max_workers=1) as worker:
        def submit(j):
            rival = pool[rng.integers(len(pool))]
            if mixed and j%8 in (2,6):
                rival = [1000.,-2,'pressure' if j%8==2 else 'call']
            elif teacher and j%4==0:
                rival = mentor
            elif diverse and j%4==2:
                rival = [1000.,-2,'pressure']
            future = worker.submit(match,deepcopy(net).eval(),rival[2],pairs,
                                   np.random.default_rng(seed*100000+j),True,
                                   clip_value='post' if post else kind=='trinal',individual=True)
            return rival,future
        pending = submit(1)
        for step in range(1,steps+1):
            rival,future = pending
            bb,data = future.result()
            actual = .5+.5*np.sign(bb.mean(0).reshape(-1,32).sum(1)).mean()
            delta = 32*(actual-1/(1+10**((rival[0]-rating)/400)))
            if rival[1]>=0:
                rating += delta
                rival[0] -= delta
            if step<steps:
                # Actor reads an immutable snapshot while the learner updates.
                pending = submit(step+1)
            replay.push(step,data)
            total += len(data[0])
            stats = []
            for _ in range(updates):
                sample,n,age = replay.sample(batch)
                stats.append(learn(net,opt,sample,kind,anchor,anchor_kl)+[n,age])
            fields = 'loss actor value entropy zero_mse kl clip_frac dual_frac'.split()
            fields += (['anchor_kl'] if anchor is not None else [])+['replay_n','age']
            row = dict(zip(fields,np.mean(stats,axis=0)))
            append(out/'train.csv',dict(step=step,hands=2*step*pairs,decisions=total,
                rival=rival[1],elo=rating,mbb=1000*bb.mean(),wins=100*(bb>0).mean(),
                ties=100*(bb==0).mean(),seconds=time.perf_counter()-start,**row))
            if step%8==0 or step==steps:
                pool.append([rating,step,deepcopy(net).eval()])
                pool.sort(key=lambda entry:(entry[0],entry[1]),reverse=True)
                pool = pool[:4]
            if step%save==0 or step==steps:
                torch.save(net.state_dict(),out/f'{step}.pt')
                print(out,step,total,round(time.perf_counter()-start,1),flush=True)
        torch.save(pool[0][2].state_dict(),out/'elo_best.pt')
        (out/'pool.json').write_text(json.dumps([(float(r),j) for r,j,_ in pool]))
    (out/'done').touch()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    for key,val in dict(steps=512,pairs=640,batch=2048,updates=2,history=8,seed=2026,save=32,threads=2).items():
        p.add_argument('--'+key,type=int,default=val)
    p.add_argument('--lr',type=float,default=.00005)
    p.add_argument('--init',default='scale/wide_extended/last.pt')
    p.add_argument('--kind',choices=['trinal','dual','ppo'],default='trinal')
    p.add_argument('--state',choices=['full','no_history','vector','joint'],default='full')
    train(**vars(p.parse_args()))
