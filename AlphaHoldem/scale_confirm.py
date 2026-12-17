"""Independent replication of the two direct final-stage comparisons."""
from scale_eval import root, load, score, torch, np
from scale_summary import output

torch.set_num_threads(2)
ref = load('extended/last.pt')
rows = []
for name,path,seed in [('wide','wide_extended',7224841),('self_only','no_pressure',9918156)]:
    y = score(load(root/path/'last.pt'),ref,seed,n=50000)
    np.save(root/f'confirm_{name}.npy',y)
    rows.append(dict(agent=name,opponent='extended',hands=2*len(y),seed=seed,bb=y.mean(),
                     ci95=1.96*y.std(ddof=1)/np.sqrt(len(y))))
    output('confirmation.csv',rows)
    print(rows[-1],flush=True)
