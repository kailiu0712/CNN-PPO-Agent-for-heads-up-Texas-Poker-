"""Fresh duplicate matches and auditable histories. Run from AlphaHoldem."""
import json
from pathlib import Path
import numpy as np
import torch
from numba import njit
from game import Table, deal, PUBLIC, rank7
from evaluate import load

OUT = Path('analysis')
STYLES = ['Random','Tight','Loose','Bluff']
RANK = '23456789TJQKA'


def cards(ids):
    return ' '.join(RANK[x%13]+'cdhs'[x//13] for x in ids)


@njit(cache=True)
def equity(visible, street, seed):
    # Draw a fresh unknown opponent and remaining board from the unseen deck.
    np.random.seed(seed)
    scores = np.zeros(len(street))
    for i, st in enumerate(street):
        a = np.empty(7, np.int64)
        b = np.empty(7, np.int64)
        n = 0
        deck = np.empty(52, np.int64)
        for c in range(52):
            if visible[i,0,c]:
                a[n] = c
                n += 1
        for c in range(52):
            if visible[i,4,c]:
                a[n] = b[n] = c
                n += 1
        left = 0
        for c in range(52):
            if not visible[i,5,c]:
                deck[left] = c
                left += 1
        for _ in range(64):
            for j in range(9-n):
                k = np.random.randint(j,left)
                deck[k], deck[j] = deck[j], deck[k]
            b[0], b[1] = deck[0],deck[1]
            for j in range(n,7):
                a[j] = b[j] = deck[2+j-n]
            x,y = rank7(a),rank7(b)
            scores[i] += (1 if x>y else .5 if x==y else 0)/64
    return scores


def opponent(t, side, state, style, rng):
    m = state[2]
    i = t.live[side]
    if style == 'Random':
        return m/m.sum(1,keepdims=True), np.full(len(i), -1.)
    e = equity(state[0].reshape(-1,6,52),t.street[i],rng.integers(2**30))
    p = t.actor[i]
    own,other = t.put[i,p],t.put[i,1-p]
    odds = (other-own)/(2*other)
    facing = m[:,0]
    # Threshold, risk premium, bluff frequency, value-bet frequency.
    threshold, margin, bluff, aggression = {
        'Tight':(.68,.16,.035,.75), 'Loose':(.59,.025,.09,.66),
        'Bluff':(.63,.08,.48,.85)}[style]
    premium = margin + .055*np.log2(np.maximum(other/100,1))
    cutoff = np.minimum(.81, odds+premium)
    cutoff = np.where((t.street[i]==0)&(other<=300), np.maximum(cutoff,
                      {'Tight':.52,'Loose':.33,'Bluff':.41}[style]), cutoff)
    cont = np.where(facing,1/(1+np.exp((cutoff-e)/.045)),1.)
    value = aggression/(1+np.exp((threshold-e)/.045))
    air = (e<.43) & (t.street[i]>0)
    stab = np.where(air,bluff,bluff*.15)*np.where(facing,.34,1.)
    raise_p = (value+(1-value)*stab)*np.where(facing,.6,1.)*m[:,8]
    raise_p *= np.where((other>=2500)&(e<.8),.15,1.)
    prob = np.zeros_like(m,float)
    prob[:,0] = 1-cont
    prob[:,1:3] = m[:,1:3]*(cont*(1-raise_p))[:,None]
    weights = m[:,3:]*np.array([.44,.32,.2,.03,.01,0.])
    weights[weights.sum(1)==0,-1] = 1
    prob[:,3:] = weights/weights.sum(1,keepdims=True)*(cont*raise_p)[:,None]
    return prob,e


@torch.inference_mode()
def simulate(net, deals, style, seed):
    rng = np.random.default_rng(seed)
    n = len(deals)
    t = Table(np.tile(deals,(2,1)))
    seat = np.repeat([0,1],n)
    histories = [[] for _ in range(2*n)]
    bases = np.zeros(2*n,int)
    while len(t.live):
        i = t.live
        p = t.actor[i]
        m,sizes = t.options()
        obs = t.observe(m)
        hero = p==seat[i]
        probs = np.zeros(m.shape)
        eq = np.full(len(i),-1.)
        for side in [hero,~hero]:
            if not side.any():
                continue
            state = tuple(x[side] for x in obs)
            if side is hero:
                probs[side] = net(*map(torch.from_numpy,state))[0].softmax(1).numpy()
            else:
                probs[side],eq[side] = opponent(t,side,state,style,rng)
        assert np.allclose(probs.sum(1),1) and not probs[~m].any()
        a = (np.log(np.maximum(probs,1e-300))+rng.gumbel(size=m.shape)).argmax(1)
        before = t.put[i].copy()
        street = t.street[i].copy()
        t.step(a,m,sizes)
        for j in np.flatnonzero(i<300):
            k = i[j]
            call = (before[j,1-p[j]]-before[j,p[j]])/100
            amount = (t.put[k,p[j]]-bases[k])/100
            act = ['fold','check',f'call {call:g}'][a[j]] if a[j]<3 else (
                ('jam to ' if a[j]==8 else 'raise to ' if call else 'bet ')+f'{amount:g}')
            histories[k].append(dict(street=int(street[j]),player='Hero' if hero[j] else style,
                pot=before[j].sum()/100,call=call,action=act,prob=probs[j,a[j]],
                probs=probs[j].tolist(),equity=eq[j] if eq[j]>=0 else None))
        new = i[street!=t.street[i]]
        bases[new] = t.put[new,0]
    pay = t.pay*(1-2*seat)/100
    records = [dict(id=j,hero=cards(d[:2]),villain=cards(d[2:4]),board=cards(d[4:]),
                    bb=pay[j],events=histories[j]) for j,d in enumerate(deals[:300])]
    return pay.reshape(2,n).mean(0),records


if __name__ == '__main__':
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    net = load('extended/last.pt')
    deals = deal(np.random.default_rng(314159),10000)
    scores = []
    for k,style in enumerate(STYLES):
        pairs,hands = simulate(net,deals,style,9200+k)
        scores.append(pairs)
        print(style, pairs.mean(), 1.96*pairs.std(ddof=1)/np.sqrt(len(pairs)),flush=True)
        (OUT/(style+'.json')).write_text(json.dumps(hands,indent=1))
    np.savetxt(OUT/'pairs.csv',np.array(scores).T,delimiter=',',header=','.join(STYLES),comments='')
