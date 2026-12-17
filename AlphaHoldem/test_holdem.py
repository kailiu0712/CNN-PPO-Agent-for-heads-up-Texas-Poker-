import unittest
import numpy as np
import torch
from expert import CARDS
from game import Table, deal, rank7, winners
from model import Policy
from play import match, gae
from train import surrogate, optimize


def rank(s):
    return rank7(np.array([CARDS[c] for c in s.split()]))


def act(t, a):
    t.step(np.array([a]), *t.options())


class Tests(unittest.TestCase):
    def test_ranking(self):
        hands = [
            "Ac 9d 8s 6h 4c 3s 2d", "Ac Ad 8s 6h 4c 3s 2d",
            "Ac Ad 8s 8h 4c 4s 2d", "Ac Ad As 8h 4c 3s 2d",
            "Ac 2d 3s 4h 5c 9s Td", "6c 2d 3s 4h 5c 9s Td",
            "Ac 2c 3c 4c 8c 9s Td", "Ac Ad As 4h 4c 4s Td",
            "Ac Ad As Ah 4c 4s Td", "Ac 2c 3c 4c 5c 9s Td"]
        self.assertTrue((np.diff(list(map(rank, hands))) > 0).all())
        self.assertGreater(rank("As Ad Ah Ac 2d 2c Ks"), rank("As Ad Ah Ac Qd Qc 2s"))
        self.assertEqual(winners(np.arange(9)[None])[0], 0)

    def test_visibility_and_order(self):
        t = Table(np.arange(9)[None])
        for n, p in zip([0,0,3,3,4,4,5,5], [0,1,1,0,1,0,1,0]):
            c, h, m = t.observe(t.options()[0])
            self.assertEqual(t.actor[0], p)
            self.assertEqual(c[0,5].sum(), 2+n)
            self.assertEqual(c[0,0,0,2*p:2*p+2].sum(), 2)
            self.assertEqual(c[0,4].sum(), n)
            act(t, 1 if m[0,1] else 2)
        self.assertFalse(len(t.live))
        self.assertEqual(t.pay[0], 0)

    def test_bets(self):
        t = Table(np.arange(9)[None])
        act(t, 5)
        self.assertEqual(t.put[0,0], 300)
        act(t, 8)
        self.assertEqual(np.flatnonzero(t.options()[0]).tolist(), [0,2])
        act(t, 0)
        self.assertEqual(t.pay[0], -300)
        t = Table(np.arange(9)[None])
        act(t, 0)
        self.assertEqual(t.pay[0], -50)

    def test_clips(self):
        r = torch.tensor([.1, 5., .1, 5.])
        torch.testing.assert_close(surrogate(r, torch.tensor([1.,1.,-1.,-1.])),
                                   torch.tensor([.1,1.2,-.8,-3.]))
        i = np.arange(2)
        record = (i, (), i, i, np.zeros(2), np.array([1.,2.]), np.array([3.,4.]))
        adv, target = gae([record, record], np.array([-5., 6.]))[-2:]
        np.testing.assert_allclose(adv.numpy()[:2], [-5.,6.])
        np.testing.assert_allclose(target.numpy(), [-1.,4.,-1.,4.])
        np.testing.assert_allclose(adv.numpy()[2:], np.array([-5.,6.])*(.999*.95))

    def test_training(self):
        net, rival = Policy(), Policy()
        before = net.actor.weight.detach().clone()
        scores, data = match(net, rival, 32, np.random.default_rng(10), True)
        self.assertLessEqual(abs(scores).max(), 200)
        optimize(net, torch.optim.Adam(net.parameters()), data)
        self.assertFalse(torch.equal(before, net.actor.weight))
        self.assertTrue(all(x.grad is None for x in rival.parameters()))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
