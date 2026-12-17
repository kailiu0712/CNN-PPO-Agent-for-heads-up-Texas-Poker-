"""Checks the translations in crossplay.py against PettingZoo and River's own Table."""
import numpy as np
import torch
from pettingzoo.classic import texas_holdem_v4
from crossplay import (CALL, CHECK, NAMES, RAISE, TO_RL, LimitTable, card_id, load_ppo, ppo_view, run)
from evaluate import load
from game import Table, winners


def test_pettingzoo_observation_and_payoff(hands=300):
    rng = np.random.default_rng(3)
    env = texas_holdem_v4.env()
    checked = 0
    for s in range(hands):
        env.reset(seed=s)
        t = LimitTable([0])
        t.games[0] = env.unwrapped.env.game       # view the real environment's game
        g = t.games[0]
        while not env.terminations[env.agent_selection]:
            o = env.observe(env.agent_selection)
            obs, legal, *_ = t.view(0)
            assert (obs == o['observation']).all() and (legal == o['action_mask']).all()
            env.step(int(rng.choice(np.flatnonzero(legal))))
            checked += 1
        pay = g.get_payoffs()
        assert env.unwrapped.rewards['player_0'] == pay[0] == -pay[1]
        if all(p.status != 'folded' for p in g.players):
            d = [card_id(c) for q in g.players for c in q.hand] + [card_id(c) for c in g.public_cards]
            assert np.sign(pay[0]) == winners(np.array([d]))[0]
    print('PettingZoo views match', checked, 'decisions')


def test_river_view_matches_table():
    # Preflop limit raise to 2 BB is exactly River's half-pot raise, so both games agree on this line.
    for s in range(50):
        for line in ([CALL, RAISE, CALL] + [CHECK]*6, ):
            lim = LimitTable([s])
            g = lim.games[0]
            sb = lim.sb[0]
            # Pop order of the remaining deck gives the board.
            d = [card_id(c) for q in (sb, 1-sb) for c in g.players[q].hand] + [card_id(c) for c in g.dealer.deck[::-1][:5]]
            tab = Table(np.array([d]))
            raises = np.zeros((1, 4), int)
            for a in line:
                m, sizes = tab.options()
                cards, hist, m = tab.observe(m)
                obs, legal, c2, h2, m2 = lim.observe()
                assert tab.actor[0] == lim.seat()[0]
                assert (cards == c2).all() and (hist == h2).all() and (m == m2).all()
                o, l = ppo_view(tab, raises, m)
                assert (o == obs).all() and (l == legal).all()
                raises[0, tab.street[0]] += a == RAISE
                tab.step(np.array([{CALL: 2, RAISE: 3, CHECK: 1}[a]]), m, sizes)
                lim.step([a], m2)
            assert not len(tab.live) and not len(lim.live)
            assert tab.pay[0]/100 == g.get_payoffs()[sb]
    print('River and PPO views match River\'s Table')


def test_cards():
    assert sorted(TO_RL) == list(range(52)) and TO_RL[51] == 0 and TO_RL[39] == 1 and TO_RL[0] == 40


def test_zero_sum_bounds():
    net = load('study/main/256.pt')
    ppo = (load_ppo('stage2_ppo.pth'), False)
    for arena, cap in (('limit', 25), ('nolimit', 200)):
        bb, _ = run(arena, net, ppo, 500, 1)
        assert np.abs(bb).max() <= cap
    a = run('limit', net, ppo, 200, 5)[0]
    assert (a == run('limit', net, ppo, 200, 5)[0]).all()


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
