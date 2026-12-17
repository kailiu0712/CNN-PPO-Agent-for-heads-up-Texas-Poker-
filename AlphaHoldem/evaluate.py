import argparse
import time
from pathlib import Path
import numpy as np
import torch
from game import Table, deal
from model import Policy
from play import match


def load(path):
    state = torch.load(path, weights_only=True)
    net = Policy(width=state['actor.weight'].shape[1]//64)
    net.load_state_dict(state)
    return net.eval()


@torch.inference_mode()
def benchmark(net):
    t = Table(deal(np.random.default_rng(1), 1))
    state = tuple(map(torch.from_numpy, t.observe(t.options()[0])))
    times = []
    for _ in range(550):
        start = time.perf_counter()
        net(*state)[0].softmax(1).multinomial(1).item()
        times.append(1000*(time.perf_counter()-start))
    print('parameters', sum(p.numel() for p in net.parameters()),
          'batch-one ms median/p95', np.round(np.percentile(times[50:], [50, 95]), 3))


def evaluate(net, rival, pairs, seed):
    rng = np.random.default_rng(seed)
    scores = np.concatenate([match(net, rival, min(2048, pairs-i), rng)[0]
                             for i in range(0, pairs, 2048)])*1000
    print(f'{2*pairs} hands {scores.mean():+.2f} +/- {1.96*scores.std(ddof=1)/np.sqrt(pairs):.2f} mbb/h (95% CI)', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('rivals', nargs='+')
    p.add_argument('--pairs', type=int, default=10000)
    p.add_argument('--seed', type=int, default=20261216)
    args = p.parse_args()
    if args.pairs < 2:
        p.error('At least two duplicate pairs required')
    torch.set_num_threads(1)
    net = load(args.model)
    print(args.model, 'seed', args.seed)
    benchmark(net)
    torch.set_num_threads(3)
    for name in args.rivals:
        print('vs', name, end=' ', flush=True)
        evaluate(net, name if name in ('random', 'call', 'tight') else load(name), args.pairs, args.seed)
