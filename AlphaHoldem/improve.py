"""Equal-budget experiments following imitation. Run from AlphaHoldem."""
from pathlib import Path
import torch
from evaluate import load
from league import train
from scale_transfer import expand

ROOT = Path('improvement')
SEEDS = (481,902)
STEPS = 128
ARMS = ('warm_rl','diverse','post','scratch','teacher')

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    torch.manual_seed(321)
    teacher = ROOT/'imitation.pt'
    policy = load('warm.pt')
    assert all(torch.count_nonzero(p)==0 for p in policy.critic.parameters())
    torch.save(expand(policy,4).state_dict(),teacher)
    for seed in SEEDS:
        for arm in ARMS:
            train(ROOT/f'{arm}_{seed}',steps=STEPS,pairs=320,batch=2048,updates=1,
                  history=8,seed=seed,init=None if arm in ('scratch','teacher') else teacher,
                  lr=.0001,save=32,threads=1,post=arm=='post',
                  teacher=teacher if arm in ('teacher','diverse') else None,
                  diverse=arm=='diverse')
