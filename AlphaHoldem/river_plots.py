"""Seed-level confidence intervals and reproducible plots for River 256."""
import csv
import torch
import numpy as np
from scipy.stats import t
from matplotlib.ticker import StrMethodFormatter,PercentFormatter
from figures import opening,plt,ink,teal,clay,muted
from river_trials import ROOT,SEEDS,BASE,TRAIL,EVAL,STEPS

BLUE='#236399'
PALETTE=[teal,BLUE,clay]
RIVALS=['River 256','Hybrid','Tight shove']


def write(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(name):
    if not name.endswith('.csv'):
        name+='.csv'
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def interval(values):
    x=np.asarray(values)
    assert len(x)==len(SEEDS) and np.isfinite(x).all()
    y=x.mean(0)
    half=t.ppf(.975,len(x)-1)*x.std(0,ddof=1)/np.sqrt(len(x))
    return y,half


def stats(x):
    mean,half=interval(x)
    return dict(mean=mean,low=mean-half,high=mean+half,sd=np.std(x,ddof=1),n=len(x))


def finish(fig,name,title,description,top=.813):
    fig.text(.068,.953,title,fontsize=18,weight='bold')
    fig.text(.068,.907,description,fontsize=10.5,color=muted)
    fig.subplots_adjust(top=top,left=.08,right=.975,bottom=.107,hspace=.45,wspace=.33)
    fig.savefig(ROOT/(name+'.png'),dpi=175,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)


def curves():
    r=read('scores.csv')
    lookup={(int(v['run']),v['step'],v['rival']):v for v in r}
    assert len(lookup)==len(r)==3*(1+len(SEEDS)*len(EVAL))
    fig,axes=plt.subplots(2,3,figsize=(14.6,7.7))
    out=[]
    for j,rival in enumerate(RIVALS):
        for i,key in enumerate(['mbb','win']):
            ax=axes[i,j]
            col=PALETTE[j]
            data=np.array([[float(lookup[(s if q else SEEDS[0],str(q),rival)][key]) for q in (*EVAL,'trail')] for s in SEEDS])
            for q,values in zip((*EVAL,'trail'),data.T):
                out.append(dict(rival=rival,step=q,metric=key,**(stats(values) if q!=0 else dict(mean=values[0],low='',high='',sd='',n=1))))
            y,e=interval(data)
            ax.plot(EVAL,data[:,:-1].T,color=col,alpha=.17,lw=.8)
            ax.fill_between(EVAL,y[:-1]-e[:-1],y[:-1]+e[:-1],color=col,alpha=.17)
            ax.plot(EVAL,y[:-1],color=col,marker='o',ms=4.3,lw=2)
            ax.axvline(144,color='#c5d0d6',ls=':',lw=1)
            ax.errorbar(164,y[-1],yerr=e[-1],fmt='D',ms=6,color=ink,capsize=4,lw=1.6)
            ax.scatter(164+np.linspace(-5,5,len(SEEDS)),data[:,-1],s=9,color=col,alpha=.4)
            ax.set_xlim(-5,178)
            ax.set_xticks([*EVAL,164],[str(q) for q in EVAL]+['Avg'])
            ax.grid(axis='y',alpha=.18)
            if i==0:
                ax.set_title('vs '+rival,fontsize=13)
                ax.axhline(0,color=muted,ls='--',lw=.85)
                ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
            else:
                ax.set_xlabel('Additional PPO iterations')
                ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
            if not j:
                ax.set_ylabel('Profit (mbb/hand)' if i==0 else 'Hands won')
    finish(fig,'performance','River 256 continuations   /   Profit and win rate across eight training seeds',
          'Thin lines show runs. Bands show pointwise 95% t intervals on fixed deals. Diamonds show the mean of eight within-run weight averages. Axes vary by opponent.')
    write('seed_intervals.csv',out)


def diagnostics():
    series=[np.genfromtxt(ROOT/str(s)/'train.csv',delimiter=',',names=True) for s in SEEDS]
    fig,axes=plt.subplots(2,2,figsize=(12,7.8))
    rows=[]
    for ax,(key,title),color in zip(axes.flat,[('loss','Total training loss'),('value','Critic mean squared error'),
                               ('entropy','Action entropy (nats)'),('anchor_kl','KL to the original River 256 policy (nats)')],
                               [teal,BLUE,clay,'#834a84']):
        x=np.arange(8,STEPS+1)
        data=np.stack([np.convolve(r[key],np.ones(8)/8,'valid') for r in series])
        y,e=interval(data)
        for q,m,h in zip(x,y,e):
            rows.append(dict(step=q,metric=key,mean=m,low=m-h,high=m+h))
        ax.plot(x,data.T,lw=.7,color=color,alpha=.15)
        ax.plot(x,y,color=color,lw=2)
        ax.fill_between(x,y-e,y+e,color=color,alpha=.18)
        ax.set_xlim(0,STEPS)
        ax.set_xticks(EVAL)
        ax.set_title(title)
        ax.set_xlabel('Additional PPO iterations')
        ax.grid(axis='y',alpha=.2)
    finish(fig,'diagnostics','Replay training   /   Stability and policy drift',
           'Each line uses an eight-iteration trailing mean within a seed. Shading shows pointwise 95% t intervals for the mean across eight independent continuations.')
    write('training_intervals.csv',rows)


def panel():
    r=read('panel.csv')
    d={(int(row['run']),row['style']):float(row['change']) for row in r}
    X=np.array([[d[s,style] for s in SEEDS] for style in ['Tight','Loose','Bluff']])
    X=np.vstack([X,X.mean(0)])
    labels=['Tight','Loose','Bluff','Equal mix']
    rows=[]
    fig,ax=plt.subplots(figsize=(11,5))
    for i,(label,x) in enumerate(zip(labels,X)):
        m,h=interval(x)
        rows.append(dict(style=label,**stats(x)))
        ax.scatter(x,3-i+np.linspace(-.13,.13,len(x)),alpha=.6,color=teal,s=25)
        ax.errorbar(m,3-i,xerr=h,fmt='D',capsize=5,lw=2,color=ink)
        ax.text(1.02,3-i,f'{m:+,.0f} ± {h:,.0f}',transform=ax.get_yaxis_transform(),va='center',weight='bold')
    ax.set_ylim(-.55,3.65)
    ax.axvline(0,lw=.8,color=muted)
    ax.set_yticks(range(4),labels[::-1])
    ax.set_xlabel('Change in mbb/hand relative to River 256')
    ax.grid(axis='x',alpha=.2)
    fig.subplots_adjust(left=.15,right=.81,top=.77,bottom=.17)
    fig.text(.065,.91,'Do the trailing averages improve on River 256?',weight='bold',fontsize=18)
    fig.text(.065,.84,'Dots show eight independently trained policies on fresh paired deals. Diamonds show the mean and 95% t interval across seeds.',fontsize=10)
    fig.savefig(ROOT/'transfer.png',dpi=175,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)
    write('panel_intervals.csv',rows)


if __name__=='__main__':
    torch.set_num_threads(1)
    opening(BASE,ROOT,'opening','River 256  /  First-action continuation')
    opening(ROOT/'River256_avg.pt',ROOT,'opening_avg','River 256 Avg  /  First-action continuation')
    curves()
    diagnostics()
    panel()
