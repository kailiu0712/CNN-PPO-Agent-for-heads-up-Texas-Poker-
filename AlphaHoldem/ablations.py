"""Matched from-scratch controls, with equal decision-update and deal budgets."""
from league import train

variants = {
    'trinal':{}, 'ppo':{'kind':'ppo'}, 'dual':{'kind':'dual'},
    'no_history':{'state':'no_history'}, 'vector':{'state':'vector'},
    'joint':{'state':'joint'}, 'fresh':{'history':0}
}

if __name__=='__main__':
    for name,change in variants.items():
        train('study/'+name,init=None,steps=160,save=40,batch=2048,pairs=320,
              updates=1,lr=.0003,seed=731,threads=2,**change)
