import numpy as np
import torch
from game import Table, deal


def gae(records, reward, clip_value=True):
    # Walk only learner decisions. Each hand has its own terminal boundary.
    nxt = np.zeros_like(reward)
    adv = np.zeros_like(reward)
    returns = reward.copy()
    terminal = np.ones(len(reward), bool)
    batches = []
    for i, obs, a, logp, v, own, opp in reversed(records):
        delta = terminal[i]*reward[i] + .999*nxt[i] - v
        adv[i] = delta + .999*.95*adv[i]
        target = np.clip(returns[i], -own, opp) if clip_value else returns[i]
        batches.append((*obs, a, logp, adv[i], target))
        returns[i] *= .999
        nxt[i] = v
        terminal[i] = False
    return tuple(torch.from_numpy(np.concatenate(x)) for x in zip(*batches))


@torch.no_grad()
def match(net, rival, pairs, rng, train=False, *, clip_value=True, individual=False):
    deals = deal(rng, pairs)
    t = Table(np.tile(deals, (2, 1)))
    seat = np.repeat([0, 1], pairs)
    records = []
    while len(t.live):
        i = t.live
        mask, sizes = t.options()
        obs = t.observe(mask)
        learner = t.actor[i] == seat[i]
        actions = np.empty(len(i), int)
        for side, agent in ((learner, net), (~learner, rival)):
            j = i[side]
            if not len(j):
                continue
            if agent == "call":
                actions[side] = np.where(mask[side, 1], 1, 2)
                continue
            if agent in ("tight", "pressure"):
                # Stress test: jam 77+ or two cards J or above, otherwise
                # check/fold. Only use this player's own hole cards.
                p = t.actor[j]
                x, y = t.deals[j, 2*p] % 13, t.deals[j, 2*p+1] % 13
                strong = ((x == y) & (x >= 5)) | (np.minimum(x, y) >= 9)
                if agent == "pressure":
                    # Vary the range and add occasional bluffs during training.
                    strong = ((x == y) | (x+y >= rng.integers(17, 23, len(j))) |
                              (rng.random(len(j)) < .04))
                actions[side] = np.where(strong, np.where(mask[side, 8], 8, 2),
                                         np.where(mask[side, 1], 1, 0))
                continue
            if agent == "random":
                actions[side] = (rng.random((len(j), 9))*mask[side]).argmax(1)
                continue
            state = tuple(x[side] for x in obs)
            logits, v = agent(*map(torch.from_numpy, state))
            lp = logits.log_softmax(1).numpy()
            # Gumbel-max sampling keeps masked actions impossible.
            a = (lp + rng.gumbel(size=lp.shape)).argmax(1)
            actions[side] = a
            if train and side is learner:
                p = seat[j]
                records.append((j, state, a, lp[np.arange(len(j)), a], v.numpy(),
                                t.put[j,p]/2000., t.put[j,1-p]/2000.))
        t.step(actions, mask, sizes)
        if train and clip_value=='post' and learner.any():
            j = i[learner]
            p = seat[j]
            records[-1] = (*records[-1][:-2], t.put[j,p]/2000., t.put[j,1-p]/2000.)
    bb = t.pay * (1-2*seat) / 100.
    scores = bb.reshape(2, pairs)
    return (scores if individual else scores.mean(0)), gae(records, bb/20., clip_value) if train else None
