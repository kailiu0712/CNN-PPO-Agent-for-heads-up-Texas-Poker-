"""Build diagnostic tables and figures after the four scale scripts finish."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('scale')
colors = ['#126690','#0c876f','#c1592b']
ink = '#173246'
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':'#abbec7','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlepad':11,'axes.titlecolor':ink,'text.color':ink,'axes.labelcolor':ink})
widths = [1,2,4]
seeds = [42,137,817]


def metrics(name):
    return np.genfromtxt(root/name/'metrics.csv',delimiter=',',names=True)


def output(name,rows):
    with (root/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def describe(name,x):
    return dict(run=name,n=len(x),loss=x['loss'].mean(),value=x['value'].mean(),
                zero=x['zero_mse'].mean(),relative=1-x['value'].sum()/x['zero_mse'].sum(),
                tail_pct=100*x['tail_fraction'].mean(),entropy=x['entropy'].mean())


def smooth(ax,x,y,c,label):
    ax.plot(x,y,color=c,alpha=.2,lw=.7)
    ax.plot(x[4:],np.convolve(y,np.ones(5)/5,'valid'),color=c,lw=2,label=label)


def finish(fig,axes,name,title,caption):
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
    fig.text(.07,.955,title,fontsize=18,weight='bold')
    fig.text(.07,.91,caption,fontsize=10)
    fig.subplots_adjust(top=.81,left=.08,right=.97,bottom=.1,hspace=.55,wspace=.26)
    fig.savefig(root/name,dpi=170,bbox_inches='tight',pad_inches=.26)
    plt.close(fig)


def controls():
    rows = []
    fig,axes = plt.subplots(2,2,figsize=(12,7.6))
    a,b,c,d = axes.flat
    for name,color,label in [('scratch',colors[0],'Random start'),('hybrid',colors[1],'Imitation start')]:
        x = metrics(name)
        for suffix,u in [('first10',x[:10]),('last10',x[-10:])]:
            rows.append(describe(name+'_'+suffix,u))
        smooth(a,x['step'],x['loss'],color,label)
    a.set_title('A   Starting weights change the loss scale')
    a.set_ylabel('Total PPO loss')
    a.legend(frameon=False)
    x = metrics('hybrid')
    for key,col,lbl in [('zero_mse',colors[2],'Always predict zero'),('value',colors[0],'Trained critic')]:
        smooth(b,x['step'],x[key],col,lbl)
    b.set_title('B   The Hybrid targets grow in magnitude')
    b.set_ylabel('Mean squared error')
    b.legend(frameon=False)
    for name,col,label in [('no_pressure',colors[0],'Self-play only'),('extended',colors[1],'Mixed run, self-play'),
                           ('wide_extended',colors[2],'Wider mixed run, self-play')]:
        x = metrics(name)
        selfplay = x[x['pressure']==0]
        rows.append(describe(name+'_self',selfplay))
        smooth(d,selfplay['step'],selfplay['value'],col,label)
        if name=='extended':
            for i,s in enumerate(['Self-play','Pressure']):
                u = x[x['pressure']==i]
                c.scatter(u['step'],u['loss'],c=colors[i+1],label=s,s=15)
        if name!='no_pressure':
            rows.append(describe(name+'_pressure',x[x['pressure']==1]))
        else:
            c.plot(x['step'],x['loss'],color=col,label='No pressure control',alpha=.75)
    c.set_title('C   Alternating opponents produce the spikes')
    c.set_ylabel('Total PPO loss')
    d.set_title('D   Critic error on self-play batches')
    d.set_ylabel('Value loss')
    for ax in [c,d]:
        ax.set_xlabel('Iteration during final stage')
        ax.legend(frameon=False,fontsize=8)
    finish(fig,axes,'controls.png','What changed the shape of the loss curve?',
        'Matched 60-iteration runs at 1,024 hands per iteration. Bold curves average five observations within each series.')
    output('controls.csv',rows)


def compare():
    rows = []
    fig,axes = plt.subplots(2,2,figsize=(12,7.6))
    a,b,c,d = axes.flat
    val = list(csv.DictReader((root/'validation.csv').open()))
    for w,col in zip(widths,colors):
        names = [f'w{w}_{s}' for s in seeds]
        curves = [metrics(n) for n in names]
        assert all(len(x)==120 for x in curves)
        params = int(next(r['params'] for r in val if r['name']==names[0]))
        label = f'{params:,} parameters'
        for n,x in zip(names,curves):
            for k,u in [('first',x[:20]),('last',x[-20:])]:
                rows.append(describe(n+'_'+k,u))
        for ax,key in [(a,'loss'),(b,'tail_fraction')]:
            y = np.mean([x[key] for x in curves],axis=0)
            smooth(ax,curves[0]['step'],y*(100 if ax==b else 1),col,label)
        for ax,rival in [(c,'extended'),(d,'small')]:
            if rival=='small' and w==1:
                continue
            tag = '_120' if rival=='extended' else ''
            results = np.stack([np.load(root/f'{n}{tag}_vs_{rival}.npy') for n in names])
            ci = 1.96*np.sqrt(results.var(1,ddof=1).sum()/results.shape[1])/len(names)
            j = widths.index(w)
            ax.scatter(j+np.linspace(-.1,.1,len(names)),results.mean(1),color=col,alpha=.48,s=25)
            ax.errorbar(j,results.mean(),yerr=ci,color=ink,fmt='D',capsize=5,markersize=5)
            print(label,rival,'mean, 95% half-width, per seed',results.mean(),ci,results.mean(1))
        v = [float(r['ref_mse']) for r in val if r['name'] in names and int(r['step'])==120]
        print('validation',label,np.mean(v),'seconds',np.mean([x['seconds'][-1] for x in curves]))
    a.set_title('A   Training loss from scratch')
    b.set_title('B   Share of large clipped targets')
    a.set_ylabel('Total PPO loss')
    b.set_ylabel('Targets of at least 100 BB in magnitude (%)')
    for ax in [a,b]:
        ax.set_xlabel('PPO iteration')
    a.legend(frameon=False,fontsize=8)
    c.set_title('C   Against the original Extended checkpoint')
    d.set_title('D   Against the small model of the same seed')
    for ax,low in [(c,0),(d,1)]:
        ax.axhline(0,color='#728898',lw=1,ls='--')
        ax.set_xticks(range(low,3),['1×','2×','4×'][low:])
        ax.set_xlim(low-.5,2.5)
        ax.set_ylabel('BB per hand')
        ax.set_xlabel('Fully connected layer width')
    finish(fig,axes,'width.png','Does a wider network play better at the same hand budget?',
        'Three training seeds. Dots show individual seeds. Diamonds show means with 95% intervals for deal and action noise only.')
    output('width.csv',rows)


def results():
    def read(name):
        with (root/name).open() as f:
            return list(csv.DictReader(f))

    def avg(rows,key):
        return np.mean([float(x[key]) for x in rows])

    def pooled(names,rival):
        samples = np.stack([np.load(root/f'{n}_vs_{rival}.npy') for n in names])
        ci = 1.96*np.sqrt(samples.var(1,ddof=1).sum()/samples.shape[1])/len(names)
        return f'{samples.mean():+.3f} ± {ci:.3f}'

    train,hold,val = read('width.csv'),read('holdout.csv'),read('validation.csv')
    lines = ['# Width sweep at a fixed hand budget','',
             'Three seeds per width, 61,440 training hands per seed. Each match column combines 30,000 evaluation hands. All profits are BB per hand with approximate 95% intervals conditional on the trained policies. A positive number favors the row model.','',
             '| Width | Parameters | vs Extended at 60 | vs Extended at 120 | vs small at 120 | vs own step 60 |',
             '|---|---:|---:|---:|---:|---:|']
    diagnostics = ['','## Critic performance','',
        '| Width | First 20 total loss | Last 20 total loss | Own-policy MSE | Own-policy error reduction vs zero | Fixed reference MSE | Fixed random MSE |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for w in widths:
        names = [f'w{w}_{s}' for s in seeds]
        v = [r for r in val if r['name'] in names and r['step']=='120']
        h = [r for r in hold if r['run'] in names]
        assert len(h)==len(v)==3
        loss = [avg([r for r in train if r['run'] in [n+'_'+tag for n in names]],'loss')
                for tag in ('first','last')]
        m = [pooled([f'{n}_{step}' for n in names],'extended') for step in (60,120)]
        m.extend([pooled(names,'small') if w!=1 else 'Reference',pooled(names,'halfway')])
        lines.append(f"| {w}× | {int(v[0]['params']):,} | "+' | '.join(m)+' |')
        diagnostics.append(f"| {w}× | {loss[0]:.3f} | {loss[1]:.3f} | {avg(h,'mse'):.3f} | {avg(h,'relative'):.1%} | {avg(v,'ref_mse'):.3f} | {avg(v,'random_mse'):.3f} |")
    lines += diagnostics + ['',
        'The two fixed sets have zero-predictor errors of 0.305 and 8.929 respectively. Their labels come from other policies. They measure transfer of the value predictions, not a ground truth for the expected return of a different strategy. The own-policy score averages the three relative error reductions on fresh hands, separately from the training loss.',
        '', '## Variation across seeds','',
        '| Width | Seed | Final vs Extended | Final vs small | Final vs halfway |',
        '|---|---:|---:|---:|---:|']
    for w in widths:
        for s in seeds:
            n = f'w{w}_{s}'
            lines.append(f"| {w}× | {s} | "+' | '.join([pooled([n+'_120'],'extended'),
                         pooled([n],'small') if w>1 else 'Reference',pooled([n],'halfway')])+' |')
    lines += ['', '[Experiment design and interpretation](README.md) · [Raw matches](matches.csv) · [Fresh self-play](holdout.csv) · [Fixed sets](validation.csv)']
    (root/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    compare()
    controls()
    results()
