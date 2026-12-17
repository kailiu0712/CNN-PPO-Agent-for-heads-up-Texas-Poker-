"""Summarize completed league runs. All figures use actual held-out hand outcomes."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from matplotlib.colors import TwoSlopeNorm

root = Path('study')
ink,blue,green,orange,grey,purple = '#122f45','#206393','#008274','#c45427','#547083','#865194'
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':'#b9c7cd','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlecolor':ink,'axes.titlepad':11,'text.color':ink,'axes.labelcolor':ink,
    'axes.formatter.useoffset':False,'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True})
labels = {'trinal':'Full / Trinal','ppo':'PPO','dual':'Dual','no_history':'No history',
          'vector':'Vector','joint':'Joint CNN','fresh':'No replay'}
rivals = {'start':'Starting policy','hybrid':'Hybrid checkpoint','shove':'Tight shove'}
colors = [green,orange,blue,purple,'#88701c','#418cbe','#6c7886']


def rows(name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def train(name):
    return np.genfromtxt(root/name/'train.csv',names=True,delimiter=',')


def finish(fig,title,sub,name):
    fig.text(.068,.959,title,fontsize=19,weight='bold')
    fig.text(.068,.912,sub,fontsize=10.5,color=grey)
    fig.subplots_adjust(top=.805,left=.082,right=.976,bottom=.105,wspace=.31,hspace=.55)
    fig.savefig(root/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.24)
    plt.close(fig)


def series(name,rival):
    r = sorted((x for x in rows('curves') if x['agent']==name and x['rival']==rival),
               key=lambda x:int(x['step']))
    return {k:np.array([float(x[k]) for x in r]) for k in ['step','mbb','ci','win','win_ci']}


def line(ax,x,y,color,label=None,n=12):
    ax.plot(x,y,color=color,alpha=.18,lw=.8)
    ax.plot(x[n-1:],np.convolve(y,np.ones(n)/n,'valid'),color=color,lw=2,label=label)


def main_plots():
    fig,axes = plt.subplots(2,3,figsize=(14,7.7))
    for j,(rival,title) in enumerate(rivals.items()):
        r = series('main',rival)
        assert len(r['step'])==17
        col = [blue,green,orange][j]
        for i,(key,ci) in enumerate([('mbb','ci'),('win','win_ci')]):
            ax = axes[i,j]
            x,y,e = r['step'],r[key],r[ci]
            ax.fill_between(x,y-e,y+e,color=col,alpha=.15)
            ax.plot(x,y,'o-',color=col,ms=3.6,lw=1.9)
            ax.set_xticks([0,128,256,384,512])
            ax.set_xlim(-5,517)
            if i==0:
                ax.set_title(title,fontsize=13)
                ax.axhline(0,color=ink,ls='--',lw=.85)
                ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            else:
                ax.set_xlabel('PPO iteration')
                ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}%'))
            if j==0:
                ax.set_ylabel('Profit (mbb/hand)' if i==0 else 'Hands won (%)')
    bounds = [a.get_ylim() for a in axes[0]]
    for a in axes[0]:
        a.set_ylim(min(x for x,_ in bounds),max(x for _,x in bounds))
    finish(fig,'Profit and hand win rate against frozen opponents',
           '4,096 hands per point, with seats swapped. Bands show approximate 95% intervals. Win-rate scales differ by opponent.','performance')
    t = train('main')
    fig,axes = plt.subplots(2,2,figsize=(12,7.6))
    for ax,key,title,col in zip(axes.flat,['loss','actor','value','kl'],
            ['Total loss','Policy loss','Critic mean squared error','Approximate KL from behavior policy'],
            [blue,orange,green,purple]):
        ax.set_title(title)
        line(ax,t['step'],t[key],col,'Critic' if key=='value' else None,16)
        if key=='value':
            line(ax,t['step'],t['zero_mse'],orange,'Always predict zero',16)
            ax.legend(frameon=False)
        ax.set_xlabel('PPO iteration')
        ax.set_xlim(0,512)
    finish(fig,'Replay training diagnostics','Faint traces show individual iterations. Bold curves show 16-iteration trailing means.','loss')


def ablation_plots():
    fig,axes = plt.subplots(3,2,figsize=(13,10.5))
    for j,(names,title) in enumerate([(['trinal','ppo','dual','fresh'],'Loss and replay'),
                                      (['trinal','no_history','vector','joint'],'State representation')]):
        for name in names:
            t = train(name)
            col = colors[list(labels).index(name)]
            style = labels[name] if name!='ppo' else 'PPO (under Dual)'
            line(axes[0,j],t['step'],t['loss'],col,style,10)
            r = series(name,'start')
            assert len(r['step'])==5
            axes[1,j].plot(r['step'],r['mbb'],'o-',color=col,ms=4,lw=1.8)
            axes[2,j].plot(r['step'],r['win'],'o-',color=col,ms=4,lw=1.8)
        axes[0,j].set_title(title,fontsize=13)
        axes[0,j].legend(ncol=2,fontsize=9,frameon=False)
        axes[2,j].set_xlabel('PPO iteration')
        for ax in axes[:,j]:
            ax.set_xticks([0,40,80,120,160])
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.1f}' if ax==axes[0,j] else '{x:,.0f}'))
    axes[0,0].set_ylabel('Total training loss')
    axes[1,0].set_ylabel('Profit vs starting policy (mbb/hand)')
    axes[2,0].set_ylabel('Hands won vs starting policy (%)')
    for a in axes[0]:
        a.set_yscale('log')
        a.set_yticks([5,10,20,40],['5','10','20','40'])
        a.minorticks_off()
    axes[0,0].set_ylabel('Total training loss (log scale)')
    for pair in axes[1:]:
        limits = [a.get_ylim() for a in pair]
        for a in pair:
            a.set_ylim(min(y[0] for y in limits),max(y[1] for y in limits))
    finish(fig,'Matched ablations from random initialization',
           '102,400 hands per run. Training traces use 10-step means. Each profit point uses 4,096 fixed test hands. Target clipping changes the loss scale.','ablations')


def tournament():
    games = rows('tournament')
    assert len(games)==21
    table = np.full((7,7),np.nan)
    results = []
    for i,name in enumerate(labels):
        profits,errors,wins = [],[],[]
        for row in games:
            if name not in (row['agent'],row['rival']):
                continue
            first = name==row['agent']
            rival = row['rival'] if first else row['agent']
            value = float(row['mbb'])*(1 if first else -1)
            table[i,list(labels).index(rival)] = value
            profits.append(value)
            errors.append(float(row['ci']))
            wins.append(float(row['win']) if first else 100-float(row['win'])-float(row['tie']))
        t = train(name)
        results.append(dict(variant=name,mbb=np.mean(profits),ci=np.linalg.norm(errors)/6,
                       win=np.mean(wins),hands=49152,loss_last20=t['loss'][-20:].mean(),
                       upper_clip_pct=100*t['dual_frac'].mean(),clip_pct=100*t['clip_frac'].mean(),
                       unique_decisions=t['decisions'][-1]))
    assert np.allclose(table,-table.T,equal_nan=True) and np.isnan(table).sum()==7
    # Avoid counting a duplicated opponent twice when PPO and Dual agree.
    if all(float(r['max_abs_difference'])==0 for r in rows('identity')):
        merged = []
        for name in labels:
            if name=='dual':
                continue
            groups = {}
            for row in games:
                x,y = ['ppo' if row[k]=='dual' else row[k] for k in ('agent','rival')]
                if x==y or name not in (x,y):
                    continue
                enemy = y if x==name else x
                win = float(row['win'])
                groups.setdefault(enemy,[]).append([
                    float(row['mbb'])*(1 if x==name else -1),float(row['ci']),
                    win if x==name else 100-win-float(row['tie'])])
            assert len(groups)==5
            pooled = [np.array(group) for group in groups.values()]
            merged.append(dict(variant=name,mbb=np.mean([g[:,0].mean() for g in pooled]),
                ci=np.linalg.norm([np.linalg.norm(g[:,1])/len(g) for g in pooled])/5,
                win=np.mean([g[:,2].mean() for g in pooled])))
        with (root/'unique.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(merged[0]))
            w.writeheader()
            w.writerows(merged)
    with (root/'summary.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    fig,(a,b) = plt.subplots(1,2,figsize=(14,7),gridspec_kw={'width_ratios':[1.4,1]})
    a.grid(False)
    vmax = np.nanmax(abs(table))
    a.imshow(table,cmap='BrBG',norm=TwoSlopeNorm(0,-vmax,vmax),aspect='auto')
    a.set_xticks(range(7),['Full','PPO','Dual','No hist.','Vector','Joint','Fresh'],fontsize=9)
    a.set_yticks(range(7),labels.values())
    a.set_title('Row model profit against each column')
    for (i,j),v in np.ndenumerate(table):
        a.text(j,i,'—' if i==j else f'{v:+,.0f}',ha='center',va='center',
               color='white' if abs(v)>.53*vmax else ink,fontsize=9)
    b.axvline(0,color=ink,lw=.9)
    for i,r in enumerate(results):
        b.errorbar(r['mbb'],i,xerr=r['ci'],fmt='o',ms=7,capsize=4,color=colors[i])
    b.set_title('Mean against all six rivals')
    b.set_yticks(range(7),labels.values())
    b.set_ylim(6.5,-.5)
    b.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    b.set_xlabel('mbb/hand')
    finish(fig,'Final round robin in milli-big-blinds per hand',
        '8,192 hands per matchup. Bars show 95% intervals for deal and action noise. Each variant has one training seed.','tournament')


if __name__=='__main__':
    main_plots()
    ablation_plots()
    tournament()
