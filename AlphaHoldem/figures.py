"""Rebuild local figures after replay_losses.py and scenarios.py."""
from itertools import combinations
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from scenarios import OUT, STYLES, RANK
from evaluate import load
from game import Table

ink, teal, clay, muted = '#132f44','#00786b','#bb4a2c','#516576'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#c6d2d7','axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.titlepad':12,'axes.titlecolor':ink,'figure.facecolor':'white'})


def save(fig,name,out=OUT):
    fig.savefig(out/(name+'.png'),dpi=190,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)


@torch.inference_mode()
def opening(checkpoint='extended/last.pt',out=OUT,name='opening',title='How often does the button continue?'):
    out.mkdir(parents=True,exist_ok=True)
    ranks = RANK[::-1]
    holes = np.array(list(combinations(range(52),2)))
    t = Table(np.pad(holes,((0,0),(0,7)),constant_values=-1))
    obs = tuple(map(torch.from_numpy,t.observe(t.options()[0])))
    net = load(checkpoint)
    prob = net(*obs)[0].double().softmax(1).numpy()
    grid = [[[] for _ in ranks] for _ in ranks]
    for (x,y),pr in zip(holes,prob):
        a,b = sorted([12-x%13,12-y%13])
        if x//13!=y//13:
            a,b = b,a
        grid[a][b].append(pr)
    z = np.zeros((13,13))
    with (out/(name+'.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['hand','combos','nonfold','fold','check','call','half','three_quarters','pot','one_half_pots','two_pots','all_in'])
        for i,j in np.ndindex(z.shape):
            g = grid[i][j]
            assert len(g)==(6 if i==j else 4 if i<j else 12)
            hand = ranks[min(i,j)]+ranks[max(i,j)]+('s' if i<j else 'o' if i>j else '')
            p = np.mean(g,0)
            z[i,j] = 1-p[0]
            w.writerow([hand,len(g),z[i,j],*p])
    print('opening',prob.mean(0),'range',z.min(),z.max())
    fig,ax = plt.subplots(figsize=(10.6,9.7))
    cmap = LinearSegmentedColormap.from_list('hand',['#ae3925','#edac75','#fff4d9','#9cd7b7','#006450'])
    im = ax.imshow(z,cmap=cmap,vmin=0,vmax=1)
    ax.set_xticks(range(13),ranks)
    ax.set_yticks(range(13),ranks)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=8)
    for i,j in np.ndindex(z.shape):
        v = z[i,j]
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,fill=False,ec='white',lw=1.55 if i==j else .24))
        label = '>99.9' if v>.999 else '<0.1' if v<.001 else f'{100*v:.1f}'
        ax.text(j,i,label,ha='center',va='center',fontsize=8.7,color='white' if v>.84 or v<.13 else ink)
    fig.colorbar(im,ax=ax,shrink=.75,pad=.03,format=PercentFormatter(1))
    fig.text(.125,.974,title,weight='bold',fontsize=20)
    fig.text(.125,.938,f'Call or raise (%)   /   Suited above the diagonal, offsuit below, pairs outlined   /   All deals {100*(1-prob[:,0].mean()):.2f}%',fontsize=11)
    save(fig,name,out)


def performance():
    s = np.loadtxt(OUT/'pairs.csv',delimiter=',',skiprows=1)*1000
    mu,ci = s.mean(0),1.96*s.std(0,ddof=1)/np.sqrt(len(s))
    fig,ax = plt.subplots(figsize=(10,3.9))
    for j,(x,e) in enumerate(zip(mu,ci)):
        ax.errorbar(x,3-j,xerr=e,fmt='o',ms=9,capsize=5,lw=2.3,color=teal if x>0 else clay)
        ax.text(1.02,3-j,f'{x:+,.0f}  ±  {e:,.0f}',transform=ax.get_yaxis_transform(),va='center',weight='bold')
    ax.axvline(0,color=muted,lw=1)
    ax.set_yticks(range(4),STYLES[::-1])
    ax.set_ylim(-.6,3.6)
    ax.grid(axis='x',alpha=.2)
    ax.set_xlabel('Model profit in milli-big-blinds per hand')
    ax.set_title('Profit against four simulated opponents',fontsize=17,pad=31)
    ax.text(0,1.025,'20,000 hands each   /   10,000 duplicate deals   /   Approximate 95% confidence intervals',transform=ax.transAxes)
    save(fig,'performance')


def losses():
    warm = [float(line.split()[2]) for line in open('warm.log',encoding='utf-16') if line.startswith('imitation')]
    assert len(warm)==7
    data = np.concatenate([np.genfromtxt(OUT/'replay'/s/'metrics.csv',delimiter=',',names=True)
                           for s in ['hybrid','robust','extended']])
    assert len(data)==165
    fig = plt.figure(figsize=(11,8.5))
    gs = fig.add_gridspec(3,3,hspace=.65,wspace=.48,height_ratios=[1.1,1,1])
    ax = fig.add_subplot(gs[0,0])
    ax.plot(range(1,8),warm,'o-',color=teal)
    ax.set_title('Imitation loss',fontsize=13)
    ax.set_xticks(range(1,8))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-entropy')
    for idx,(key,title) in enumerate([('loss','Total PPO loss'),('policy','Policy loss'),('value','Value loss')]):
        ax = fig.add_subplot(gs[0,1:] if idx==0 else gs[idx,:])
        for a,b,label in [(0,60,'Hybrid'),(60,105,'Robust'),(105,165,'Extended')]:
            x = np.arange(a+1,b+1)
            y = data[key][a:b]
            pressure = data['pressure'][a:b]>0
            ax.plot(x,y,color='#b3c7d0',lw=.75)
            ax.scatter(x[~pressure],y[~pressure],s=8,color=teal)
            ax.scatter(x[pressure],y[pressure],s=11,color=clay)
            ax.plot(x[4:],np.convolve(y,np.ones(5)/5,'valid'),color=ink,lw=1.7)
            if a:
                ax.axvline(a+.5,color=muted,lw=.9,ls='--')
            ax.text((a+b)/2,1.02,label,ha='center',transform=ax.get_xaxis_transform(),fontsize=9)
        ax.set_title(title,fontsize=13,pad=19)
        ax.set_xticks([1,30,60,85,105,135,165])
        ax.set_xlim(0,166)
        ax.grid(axis='y',alpha=.2)
        if idx==2:
            ax.set_xlabel('Training iteration across stages')
    fig.text(.125,.99,'Training losses across the three PPO stages',fontsize=19,weight='bold')
    fig.text(.125,.95,'Teal dots show self-play. Orange dots show pressure batches. Dark lines show trailing five-iteration means.',fontsize=10)
    save(fig,'loss')


if __name__ == '__main__':
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    opening()
    performance()
    losses()
