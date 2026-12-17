"""Summarize equal-weight replications with paired-deal standard errors."""
from improve import ROOT, SEEDS, ARMS
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

names={'imitation':'Imitation','scratch':'From scratch','teacher':'Teacher as rival',
       'warm_rl':'Self-play','diverse':'Mixed league','post':'Post-action clip','midpoint':'River 256'}
styles=['Tight','Loose','Bluff']
order=['warm_rl','diverse','post','midpoint']


def read(pattern):
    y=np.stack([np.load(ROOT/pattern.format(seed=s)) for s in SEEDS])
    return y.mean(axis=1) if y.ndim==3 else y


def stats(x):
    m=x.mean(axis=1)*1000
    ci=1.96*1000*np.linalg.norm(x.std(axis=1,ddof=1)/np.sqrt(x.shape[1]))/len(x)
    return dict(mbb=m.mean(),ci=ci,rep1=m[0],rep2=m[1],hands=2*x.size)


def summarize():
    results=[]
    for n in ['imitation',*ARMS]:
        for k in ['imitation','hybrid','midpoint','shove','scratch']:
            pat=n+'_{seed}_vs_'+k+'.npy'
            if (ROOT/pat.format(seed=SEEDS[0])).exists():
                results.append(dict(name=n,test=k,**stats(read(pat))))
    for n in ['imitation',*order]:
        if n!='imitation':
            results.append(dict(name=n,test='direct',**stats(read('confirm_'+n+'_{seed}.npy'))))
        panels=[]
        for style in styles:
            x=read(style+'_'+n+'_{seed}.npy')
            panels.append(x)
            results.append(dict(name=n,test=style,**stats(x)))
        x=np.stack(panels)
        if n=='imitation':
            base=x
        for test,data in [('panel',x),('change',x-base)]:
            r=stats(data.transpose(1,0,2).reshape(2,-1))
            r['ci']=1.96*1000*np.linalg.norm(data.std(axis=-1,ddof=1)/np.sqrt(data.shape[-1]))/6
            results.append(dict(name=n,test=test,**r))
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    return {(r['name'],r['test']):r for r in results}


if __name__=='__main__':
    metrics=summarize()
    ink='#182f44'
    plt.rcParams.update({'font.size':11,'text.color':ink,'axes.titlecolor':ink,'axes.labelcolor':ink,
        'axes.edgecolor':'#b8c6ce','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.9),sharey=True)
    for ax,title,k in zip(axes,['Against imitation directly','Change vs three held-out styles'],['direct','change']):
        ax.axvline(0,color='#455969',lw=1)
        for i,n in enumerate(order):
            r=metrics[n,k]
            color='#007e6b' if r['mbb']>0 else '#b5442c'
            ax.errorbar(r['mbb'],3-i,xerr=r['ci'],fmt='o',ms=8,color=color,capsize=4,lw=2)
            ax.text(r['mbb'],3-i+.21,f"{r['mbb']:+,.0f}",ha='center',color=color,weight='bold')
        ax.set_yticks(range(4),[names[n] for n in order[::-1]])
        ax.set_ylim(-.5,3.65)
        ax.tick_params(axis='y',length=0)
        ax.set_title(title,loc='left',pad=14,weight='bold',fontsize=13)
        ax.set_xlabel('mbb per hand')
        ax.grid(axis='x',alpha=.2)
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.set_axisbelow(True)
    fig.subplots_adjust(top=.73,left=.155,right=.97,bottom=.16,wspace=.15)
    fig.text(.055,.92,'Does reinforcement learning improve on imitation?',weight='bold',fontsize=19)
    fig.text(.055,.845,'Left: 50,000 direct hands each. Right: paired change in profit against tight, loose and bluffing bots over 36,000 hands each.',fontsize=10)
    fig.savefig(ROOT/'comparison.png',dpi=170,bbox_inches='tight',pad_inches=.25)
