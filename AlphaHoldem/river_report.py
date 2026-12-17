"""Rebuild the numerical report and validate the saved seed averages."""
import csv
import numpy as np
import torch
from river_trials import SEEDS,ROOT,STEPS,TRAIL,BASE
from river_plots import read,interval,stats,write


def pm(m,h):
    return f'{float(m):+,.0f} ± {float(h):,.0f}'


def check():
    torch.set_num_threads(1)
    def state(path):
        return torch.load(path,weights_only=True,map_location='cpu')
    base=state(BASE)
    merged=state(ROOT/'River256_avg.pt')
    total={k:torch.zeros_like(v,dtype=torch.float64) for k,v in base.items()}
    count=0
    for seed in SEEDS:
        folder=ROOT/str(seed)
        start=state(folder/'0.pt')
        assert all(torch.equal(base[k],start[k]) for k in base)
        for step in TRAIL:
            for k,v in state(folder/f'{step}.pt').items():
                total[k]+=v.double()
        with (folder/'train.csv').open() as f:
            r=list(csv.DictReader(f))
        assert len(r)==STEPS and all(float(row['replay_n'])==1024 for row in r[1:])
        count+=int(r[-1]['decisions'])
    for k,v in total.items():
        torch.testing.assert_close((v/(len(SEEDS)*len(TRAIL))).float(),merged[k],atol=1e-7,rtol=1e-6)
    for name in ('opening','opening_avg'):
        rows=read(name)
        assert len(rows)==169 and sum(int(r['combos']) for r in rows)==1326
    return count


def opening(name):
    return sum(float(r['nonfold'])*int(r['combos']) for r in read(name))/1326


if __name__=='__main__':
    count=check()
    hold=read('holdout')
    assert len(hold)==4
    paired=read('paired')
    assert len(paired)==6
    confirm=hold[0]
    head=np.array([float(r['mbb']) for r in read('vs_endpoint')])
    mean,hw=interval(head)
    write('endpoint_interval.csv',[stats(head)])
    field=np.array([np.load(ROOT/'eval'/f'style_{s}.npy') for s in ['Tight','Loose','Bluff']])*1000
    delta=field[:,0]-field[:,1]
    half=1.96*np.linalg.norm(delta.std(1,ddof=1))/3/np.sqrt(delta.shape[1])
    low,high=float(confirm['mbb'])-float(confirm['ci']),float(confirm['mbb'])+float(confirm['ci'])
    result='positive' if low>0 else 'negative' if high<0 else 'inconclusive'
    body=f"""# River 256 and River Avg

River Avg scored **{pm(confirm['mbb'],confirm['ci'])} mbb/hand** against the original over 100,000 fresh hands. The direct result is {result} at the 95% level. Against the three probabilistic styles its equal-weight change was **{pm(delta.mean(),half)} mbb/hand**. Both of these checks compare fixed policies. See the separate seed-level analysis below.

[Original opening grid](opening.png) · [Averaged opening grid](opening_avg.png) · [Weights](River256_avg.pt) · [Play both](../RiverRoom.html)

## Opening decisions

The original continues on {opening('opening'):.2%} of button deals. The weight average continues on {opening('opening_avg'):.2%}. Each grid enumerates all 1,326 two-card combinations, with six combinations per pair, four per suited class and twelve per offsuit class. Cell values are masked policy probabilities without sampling. No confidence interval is needed for the fixed policies' exact opening probabilities.

![River 256 opening](opening.png)

## How the eight continuations performed

All runs start from the same verified checkpoint. They collectively played {len(SEEDS)*STEPS*768:,} new hands and collected {count:,} learner decisions. The seeds vary deals, action sampling, replay sampling and opponent selection. An iteration on these plots is an additional update after the original checkpoint. The reference policy at step zero is common to all runs.

![Fixed opponent results](performance.png)

The table gives mean profit with pointwise 95% Student t intervals across eight continuations. Each run played 3,072 hands against each rival at each evaluation. Using common evaluation deals keeps the test set fixed. The intervals describe training variation conditional on those deals. They do not cover new deal samples. The final column averages performance across separately smoothed models, each built from five late checkpoints.

| Rival | Step 64 | Step 128 | Within-run average |
|---|---:|---:|---:|
"""
    rows=read('seed_intervals')
    for name in ('River 256','Hybrid','Tight shove'):
        vals=[]
        for step in ('64','128','trail'):
            row=next(r for r in rows if r['metric']=='mbb' and r['step']==step and r['rival']==name)
            vals.append(pm(row['mean'],float(row['high'])-float(row['mean'])))
        body+='| '+name+' | '+' | '.join(vals)+' |\n'
    body+=f"""
## Do trailing averages help?

Each seed's averaged policy played its own final checkpoint on 8,192 fresh hands. The eight-run mean was **{pm(mean,hw)} mbb/hand**. The interval uses eight paired run-level estimates. {int((head>0).sum())} of eight point estimates favored smoothing. This compares smoothing within runs and does not isolate the effect of combining different seeds.

The following independent panel uses fresh deals for each seed. The same deals and seats are used for each run's policy and its River 256 reference. Each confidence interval therefore includes both continuation variability and finite-deal noise. The equal mix first averages the three changes within each run and then computes a t interval across the eight runs.

![Fresh paired tests](transfer.png)

## One combined model on independent deals

This checkpoint averages parameters across all forty prespecified snapshots. A nonlinear policy's predictions can differ from the mean of the individual policies' predictions. These intervals measure deal and action variation for the exported model only.

| Opponent | Hands | Profit in mbb/hand | Won | Tied |
|---|---:|---:|---:|---:|
"""
    for r in hold:
        body+=f"| {r['rival']} | {int(r['hands']):,} | {pm(r['mbb'],r['ci'])} | {float(r['win']):.2f}% | {float(r['tie']):.2f}% |\n"
    body+="""
### Same-deal changes from the original

| Opponent | Hands per model | River 256 | River Avg | Paired change in mbb/hand |
|---|---:|---:|---:|---:|
"""
    for r in paired:
        body+=f"| {r['opponent']} | {int(r['hands_each']):,} | {float(r['baseline']):+,.0f} | {float(r['merged']):+,.0f} | {pm(r['delta'],r['halfwidth'])} |\n"
    body+=f"| Equal mix of Tight, Loose and Bluff | 36,000 | {field[:,1].mean():+,.0f} | {field[:,0].mean():+,.0f} | {pm(delta.mean(),half)} |\n"
    body+="""
Tight shove is a fixed preflop strength rule. Tight, Loose and Bluff use probabilistic equity and pot-odds rules, including postflop decisions. No benchmark bot other than River 256 was used as a frozen training rival. Simulations are local and results do not establish professional strength.

## Training behavior

![Training and policy drift](diagnostics.png)

[Training protocol and reproducibility](README.md) · [Per-seed scores](scores.csv) · [Seed intervals](seed_intervals.csv) · [Per-run comparisons](vs_endpoint.csv) · [Paired panel](panel.csv) · [Independent checks](holdout.csv)
"""
    (ROOT/'results.md').write_text(body,encoding='utf8')
    print(body[:550])
