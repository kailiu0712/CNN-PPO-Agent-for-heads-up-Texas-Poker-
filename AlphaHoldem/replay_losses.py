from pathlib import Path
import subprocess
import sys
import torch

for stage, steps, pressure, seed in [('hybrid',60,0,42), ('robust',45,3,42), ('extended',60,2,123)]:
    out = Path('analysis')/'replay'/stage
    subprocess.run([sys.executable, 'train.py', '--out', str(out), '--steps', str(steps),
                    '--init', stage+'/initial.pt', '--pressure', str(pressure),
                    '--seed', str(seed), '--lr', '0.00005'], check=True)
    for mode in ['best.pt','last.pt']:
        a,b = [torch.load(p/mode,weights_only=True) for p in (out, Path(stage))]
        print(stage, mode, 'max weight difference', max((a[k]-b[k]).abs().max().item() for k in a), flush=True)
