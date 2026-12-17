import argparse
import csv
import copy
import time
from pathlib import Path
import numpy as np
import torch
from model import Policy, warm_start
from play import match


def surrogate(ratio, advantage):
    positive = ratio.clamp(max=1.2)
    negative = ratio.clamp(.8, 3.)
    return torch.where(advantage < 0, negative, positive)*advantage


def optimize(net, opt, data):
    totals = np.zeros(4)
    c, h, m, a, old, adv, target = data
    # Scale without centering to preserve the sign for Eq. 3.
    adv = adv.float()/adv.float().std(unbiased=False).clamp_min(.01)
    for _ in range(2):
        for i in torch.randperm(len(a)).split(512):
            logits, v = net(c[i], h[i], m[i])
            lp = logits.log_softmax(1)
            ratio = (lp.gather(1, a[i,None]).flatten()-old[i]).exp()
            entropy = -(lp.exp()*lp).sum(1).mean()
            value = (target[i].float()-v).square().mean()
            policy = -surrogate(ratio, adv[i]).mean()
            loss = policy + .5*value - .005*entropy
            totals += len(i)*np.array([x.item() for x in (loss, policy, value, entropy)])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
            opt.step()
    return totals/(2*len(a))


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    net = Policy(width=args.width)
    if args.init:
        net.load_state_dict(torch.load(args.init, weights_only=True))
    elif args.matches:
        warm_start(net, args.matches, args.epochs)
    torch.save(net.state_dict(), out/'initial.pt')
    pool = [[1000., 0, copy.deepcopy(net)]]
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    samples = 0
    rating = 1000.
    with (out/'metrics.csv').open('w', newline='') as f:
        csv.writer(f).writerow(['step','pressure','samples','loss','policy','value','entropy',
                                'zero_mse','target_var','tail_fraction','seconds'])
    for step in range(1, args.steps+1):
        rival = pool[rng.integers(len(pool))]
        pressure = args.pressure and step % args.pressure == 0
        scores, data = match(net, 'pressure' if pressure else rival[2], args.pairs, rng, True)
        # Elo game = sign of net chips in a block of duplicate deals.
        actual = .5 + .5*np.sign(scores.reshape(-1, 32).sum(1)).mean()
        change = 32*(actual-1/(1+10**((rival[0]-rating)/400)))
        if not pressure:
            rating += change
            rival[0] -= change
        samples += len(data[0])
        metrics = optimize(net, opt, data)
        with (out/'metrics.csv').open('a', newline='') as f:
            target = data[-1]
            csv.writer(f).writerow([step, int(pressure), len(data[0]), *metrics,
                target.square().mean().item(), target.var(unbiased=False).item(),
                (target.abs()>=5).double().mean().item(),time.perf_counter()-start])
        if step % args.interval == 0 or step == args.steps:
            # Rating summarizes the just-completed interval of rollouts.
            pool.append([rating, step, copy.deepcopy(net)])
            pool.sort(key=lambda x: (x[0], x[1]), reverse=True)
            pool = pool[:args.k]
            torch.save(net.state_dict(), out/'last.pt')
            torch.save(pool[0][2].state_dict(), out/'best.pt')
            if args.save_every and step % args.save_every == 0:
                torch.save(net.state_dict(), out/f'step{step}.pt')
            print(step, 'hands', 2*args.pairs*step, 'samples', samples,
                  'seconds', round(time.perf_counter()-start, 2),
                  'pool (step, Elo)', [(j, round(r, 1)) for r,j,_ in pool], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name, default in dict(steps=60, pairs=512, interval=5, k=4, threads=3,
                              seed=42, matches=0, epochs=7).items():
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--init')
    p.add_argument('--width',type=int,default=1)
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--pressure', type=int, default=0,
                   help='Use a randomized shove opponent every N batches (0 disables)')
    p.add_argument('--out', default='run')
    p.add_argument('--lr', type=float, default=.0003)
    args = p.parse_args()
    if args.pairs % 32 or min(args.pairs, args.k, args.steps, args.interval) < 1:
        p.error('Use positive counts and a multiple of 32 pairs')
    if args.init and args.matches:
        p.error('Choose either --init or --matches')
    main(args)
