from argparse import Namespace
from pathlib import Path
from train import main

root = Path('scale')
seeds = (42, 137, 817)
widths = (1, 2, 4)

def run(name,seed,width,steps=120,pairs=256,init=None,pressure=0,lr=.0003):
    out = root/name
    if (out/'done').exists():
        return
    print('Starting',name,flush=True)
    main(Namespace(out=out,seed=seed,width=width,steps=steps,pairs=pairs,init=init,
                   matches=0,pressure=pressure,lr=lr,k=4,interval=5,threads=3,save_every=60))
    (out/'done').touch()

if __name__=='__main__':
    for seed in seeds:
        for w in widths:
            run(f'w{w}_{seed}',seed,w)
