"""River (no-limit, 200 BB) against Texas/2-stage_ppo_v3 (RLCard limit hold'em), on both home games.

limit    RLCard's own limit game. River sees the no-limit mask it was trained with. Any raise it
         picks becomes the one legal limit raise. Raises enter its history as half-pot, the nearest size.
nolimit  River's Table. The PPO sees its usual 72 inputs (cards, raises per street). Its raise becomes
         the smallest legal size, it keeps its four-raise cap, and folding for free becomes a check.
Every deal is played twice with the agents swapped. Scores are from River's side, in BB per hand.
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from rlcard.games.limitholdem import Game, PlayerStatus
from evaluate import load
from game import PUBLIC, SIZES, STACK, Table, deal, winners

PPO_DIR = Path(__file__).resolve().parent.parent/'Texas'/'2-stage_ppo_v3'
sys.path.append(str(PPO_DIR))
from PPO_v2 import PolicyNetwork  # noqa: E402

CALL, RAISE, FOLD, CHECK = range(4)
NAMES = ['call', 'raise', 'fold', 'check']
# Card ids here are suit*13+rank with suits cdhs and ranks 2..A. RLCard uses SHDC and A..K.
TO_RL = np.array([(3-c//13)*13 + (c % 13+1) % 13 for c in range(52)])


def card_id(card):
    return 'CDHS'.index(card.suit)*13 + '23456789TJQKA'.index(card.rank)


def load_ppo(name):
    net = PolicyNetwork(72, 4)
    net.load_state_dict(torch.load(PPO_DIR/'models'/name, map_location='cpu', weights_only=True))
    return net.eval()


@torch.inference_mode()
def pick(logits, mask, rng, greedy=False):
    lp = logits.numpy().astype(float)
    lp = np.where(mask, lp, -np.inf)
    return (lp if greedy else lp + rng.gumbel(size=lp.shape)).argmax(1)


@torch.inference_mode()
def ppo_act(agent, obs, mask, rng):
    if agent == 'random':
        return pick(torch.zeros(mask.shape), mask, rng)
    net, greedy = agent
    return pick(net(torch.from_numpy(obs.astype(np.float32))), mask, rng, greedy)


@torch.inference_mode()
def river_act(net, cards, hist, mask, rng):
    return pick(net(*map(torch.from_numpy, (cards, hist, mask)))[0], mask, rng)


class LimitTable:
    """Many RLCard limit games in step, with both agents' views of each."""
    def __init__(self, seeds, forced=False):
        self.games = []
        for s in seeds:
            g = Game()
            g.np_random = np.random.RandomState(s)
            g.init_game()
            self.games.append(g)
        n = len(seeds)
        self.sb = np.array([int(g.players[1].in_chips == 1) for g in self.games])
        self.hist = np.zeros((n, 24, 4, 9), np.uint8)
        self.pos, self.street = np.zeros((2, n), int)
        self.minimum = np.full(n, 100)
        self.live = np.arange(n)
        self.forced = forced

    def view(self, i):
        """PPO observation and mask, River cards and mask for the player to act."""
        g = self.games[i]
        me = g.game_pointer
        hole = [card_id(c) for c in g.players[me].hand]
        board = [card_id(c) for c in g.public_cards]
        obs = np.zeros(72)
        obs[TO_RL[hole+board]] = 1
        obs[52+5*np.arange(4)+np.array(g.history_raise_nums)] = 1
        legal = g.get_legal_actions()
        cards = np.zeros((6, 52), np.uint8)
        cards[0, hole] = cards[5, hole+board] = 1
        cards[4, board] = 1
        for k, c in enumerate(board):
            cards[max(1, k-1), c] = 1
        own, opp = 50*g.players[me].in_chips, 50*g.players[1-me].in_chips
        size = opp + np.rint(2*opp*SIZES).astype(int)
        can = 'raise' in legal
        raises = (size < STACK) & (size >= opp+self.minimum[i]) & can
        if self.forced:
            raises[1:] = False
        mask = np.r_[own < opp, own >= opp, own < opp, raises, can and not self.forced]
        return obs, np.array([a in legal for a in NAMES]), cards.reshape(6, 4, 13), mask

    def seat(self):
        """0 if the player to act is the small blind, as in River's history rows."""
        i = self.live
        return np.array([self.games[j].game_pointer for j in i]) ^ self.sb[i]

    def observe(self):
        obs, legal, cards, mask = map(np.array, zip(*(self.view(i) for i in self.live)))
        h = self.hist[self.live]
        h[np.arange(len(h)), self.street[self.live]*6+self.pos[self.live], 3] = mask
        return obs, legal, cards, h, mask

    def step(self, actions, mask):
        keep = []
        for i, a, m, p in zip(self.live, actions, mask, self.seat()):
            g = self.games[i]
            slot = self.street[i]*6 + self.pos[i]
            k = {CALL: 2, RAISE: 3, FOLD: 0, CHECK: 1}[a]
            self.hist[i, slot, 3] = m
            self.hist[i, slot, p, k] = self.hist[i, slot, 2, k] = 1
            if a == RAISE:
                self.minimum[i] = 50*g.round.raise_amount
            g.step(NAMES[a])
            self.pos[i] += 1
            if g.round_counter != self.street[i]:
                self.street[i], self.pos[i], self.minimum[i] = g.round_counter, 0, 100
            if not g.is_over():
                keep.append(i)
        self.live = np.array(keep, int)


def to_limit(a):
    # River fold, check, call, then any raise.
    return np.array([FOLD, CHECK, CALL] + [RAISE]*6)[a]


def play_limit(river, rival, pairs, rng, stats, forced=False):
    seeds = np.tile(rng.integers(2**31, size=pairs), 2)
    t = LimitTable(seeds, forced)
    side = np.repeat([0, 1], pairs)           # River's RLCard player id
    while len(t.live):
        turn = np.array([t.games[i].game_pointer for i in t.live]) == side[t.live]
        obs, legal, cards, hist, mask = t.observe()
        act = np.empty(len(turn), int)
        if turn.any():
            act[turn] = to_limit(river_act(river, cards[turn], hist[turn], mask[turn], rng))
        if (~turn).any():
            act[~turn] = ppo_act(rival, obs[~turn], legal[~turn], rng)
        count(stats, turn, act, legal[:, CALL])
        t.step(act, mask)
    pay = np.array([g.get_payoffs()[s] for g, s in zip(t.games, side)], float)
    fold = np.array([any(p.status == 'folded' for p in g.players) for g in t.games])
    stats['showdown'] = stats.get('showdown', 0) + (~fold).sum()
    return pay.reshape(2, pairs)


def ppo_view(t, raises, mask):
    """The PPO's 72 inputs and four-action mask at River's no-limit Table."""
    i, p = t.live, t.actor[t.live]
    obs = np.zeros((len(i), 72))
    rows = np.arange(len(i))
    for k in range(2):
        obs[rows, TO_RL[t.deals[i, 2*p+k]]] = 1
    for k in range(5):
        ok = PUBLIC[t.street[i]] > k
        obs[rows[ok], TO_RL[t.deals[i[ok], 4+k]]] = 1
    for s in range(4):
        obs[rows, 52+5*s+np.minimum(raises[i, s], 4)] = 1
    can = mask[:, 3:].any(1) & (raises[i, t.street[i]] < 4)
    return obs, np.column_stack((mask[:, 2], can, np.ones(len(i), bool), mask[:, 1]))


def play_nolimit(river, rival, pairs, rng, stats, forced=False):
    t = Table(np.tile(deal(rng, pairs), (2, 1)))
    seat = np.repeat([0, 1], pairs)
    raises = np.zeros((2*pairs, 4), int)
    folded = np.zeros(2*pairs, bool)
    while len(t.live):
        i = t.live
        mask, sizes = t.options()
        cards, hist, mask = t.observe(mask)
        turn = t.actor[i] == seat[i]
        act, simple = np.empty((2, len(i)), int)
        if turn.any():
            a = river_act(river, cards[turn], hist[turn], mask[turn], rng)
            act[turn], simple[turn] = a, to_limit(a)
        if (~turn).any():
            obs, legal = ppo_view(t, raises, mask)
            a = ppo_act(rival, obs[~turn], legal[~turn], rng)
            m = mask[~turn]
            free = (a == FOLD) & m[:, 1]
            stats['free_folds'] = stats.get('free_folds', 0) + free.sum()
            smallest = 3 + m[:, 3:].argmax(1)
            act[~turn] = np.select([a == CALL, a == RAISE, (a == CHECK) | free], [2, smallest, 1], 0)
            simple[~turn] = np.where(free, CHECK, a)
        count(stats, turn, simple, mask[:, 2])
        r = act >= 3
        raises[i[r], t.street[i[r]]] += 1
        folded[i[act == 0]] = True
        t.step(act, mask, sizes)
    stats['showdown'] = stats.get('showdown', 0) + (~folded).sum()
    stats['allin'] = stats.get('allin', 0) + (t.put == STACK).all(1).sum()
    return (t.pay*(1-2*seat)/100).reshape(2, pairs)


def count(stats, turn, act, facing):
    for who, side in (('river', turn), ('ppo', ~turn)):
        for f in (0, 1):
            key = (who, 'facing' if f else 'unbet')
            stats[key] = stats.get(key, np.zeros(4, int)) + np.bincount(act[side & (facing == f)], minlength=4)


def run(arena, river, rival, pairs, seed, batch=2048, **kw):
    rng = np.random.default_rng(seed)
    play = play_limit if arena == 'limit' else play_nolimit
    stats = {}
    bb = np.concatenate([play(river, rival, min(batch, pairs-k), rng, stats, **kw)
                         for k in range(0, pairs, batch)], 1)
    return bb, stats


def interval(x):
    x = x.mean(0)                             # one value per duplicate deal
    return x.mean(), 1.96*x.std(ddof=1)/np.sqrt(len(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--river', default='study/main/256.pt')
    p.add_argument('--pairs', type=int, default=50000)
    p.add_argument('--seed', type=int, default=90210)
    p.add_argument('--out', default='crossplay/results.csv')
    args = p.parse_args()
    torch.set_num_threads(3)
    river = load(args.river)
    s1, s2 = load_ppo('stage1_ppo.pth'), load_ppo('stage2_ppo.pth')
    rivals = {'stage2 greedy': (s2, True), 'stage2 sampled': (s2, False),
              'stage1 greedy': (s1, True), 'stage1 sampled': (s1, False), 'random': 'random'}
    rows = []
    for arena in ('limit', 'nolimit'):
        for k, (name, rival) in enumerate(rivals.items()):
            for forced in ((False, True) if arena == 'limit' and name.startswith('stage2') else (False,)):
                bb, st = run(arena, river, rival, args.pairs, args.seed+k, forced=forced)
                mean, half = interval(bb)
                n = bb.size
                win, wh = interval(bb > 0)
                row = dict(arena=arena, rival=name, river_mask='limit' if forced else 'no-limit', hands=n,
                           bb_per_hand=mean, bb_ci=half, river_win=win, win_ci=wh,
                           tie=(bb == 0).mean(), ppo_win=(bb < 0).mean(), median_bb=np.median(bb),
                           avg_won=bb[bb > 0].mean(), avg_lost=-bb[bb < 0].mean(),
                           showdown=st['showdown']/n, both_allin=st.get('allin', 0)/n,
                           ppo_free_folds=st.get('free_folds', 0)/n)
                for who in ('river', 'ppo'):
                    for s in ('unbet', 'facing'):
                        c = st[who, s]/max(1, st[who, s].sum())
                        row.update({f'{who}_{s}_{x}': c[j] for j, x in enumerate(NAMES)})
                rows.append(row)
                print(f"{arena:8}{name:15}{row['river_mask']:9}{n} hands {mean:+.3f} +/- {half:.3f} BB/h  "
                      f"win {win:.2%} tie {row['tie']:.2%} ppo {row['ppo_win']:.2%}", flush=True)
                with open(args.out, 'w', newline='') as f:
                    w = csv.DictWriter(f, rows[0])
                    w.writeheader()
                    w.writerows(rows)


if __name__ == '__main__':
    main()
