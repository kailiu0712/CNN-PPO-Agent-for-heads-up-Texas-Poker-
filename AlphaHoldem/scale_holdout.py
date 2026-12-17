"""Independent self-play rollouts to test each final critic under its own policy."""
import numpy as np
import torch
from scale_eval import wait_for,load,match,root,widths,seeds
from scale_summary import output


@torch.inference_mode()
def check(name,seed):
    wait_for(root/name)
    net = load(root/name/'last.pt')
    rng = np.random.default_rng(410000+seed)
    errors,targets = [],[]
    for _ in range(4):
        _,data = match(net,net,1024,rng,True)
        c,h,m,_,_,_,y = data
        v = torch.cat([net(c[j:j+512],h[j:j+512],m[j:j+512])[1] for j in range(0,len(c),512)])
        errors.append((v-y).numpy())
        targets.append(y.numpy())
    e,y = np.concatenate(errors),np.concatenate(targets)
    return dict(run=name,hands=8192,decisions=len(e),mse=np.mean(e**2),
                zero=np.mean(y**2),relative=1-np.mean(e**2)/np.mean(y**2),
                explained=1-e.var()/y.var(),tail_pct=100*np.mean(np.abs(y)>=5))


if __name__=='__main__':
    torch.set_num_threads(2)
    rows = []
    for name,seed in ([(f'w{w}_{s}',s) for s in seeds for w in widths]+
                       [(n,123) for n in ['extended','no_pressure','wide_extended']]):
        rows.append(check(name,seed))
        output('holdout.csv',rows)
        print(rows[-1],flush=True)
