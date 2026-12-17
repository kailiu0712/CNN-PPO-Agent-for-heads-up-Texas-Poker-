"""Fresh independent deals for the fixed-reference ablation comparison."""
import torch
from league_checks import wait
from league_eval import test, ROOT,load_model,load,ANCHOR
from ablations import variants

if __name__=='__main__':
    torch.set_num_threads(1)
    ref = load(ANCHOR)
    for name in variants:
        wait(name,160)
        test('reference.csv',name,160,'start',load_model(ROOT/name,160),ref,10000,6400310)
