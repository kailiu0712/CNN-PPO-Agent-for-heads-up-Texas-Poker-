import unittest
import numpy as np
import torch
from game import Table,deal
from league import Replay,objective,make_model
from league_eval import summarize
from play import gae,match
from train import surrogate


class LeagueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_buffer_alignment_and_eviction(self):
        b = Replay(2,99)
        for step in range(1,5):
            x = torch.arange(100)+step*100
            b.push(step,(x,x*2))
        (v,d),n,age = b.sample(64)
        self.assertTrue(torch.equal(v*2,d))
        self.assertEqual(n,32)
        self.assertTrue(1<=age<=2)
        self.assertTrue((v>=200).all())
        self.assertEqual(int((v>=400).sum()),32)
        fresh = Replay(0,13)
        fresh.push(10,(v,))
        self.assertEqual(fresh.sample(128)[1],0)

    def test_objectives(self):
        r = torch.tensor([.1,1.,5.,.1,1.,5.])
        a = torch.tensor([1.,1.,1.,-1.,-1.,-1.])
        torch.testing.assert_close(objective(r,a,'trinal'),-surrogate(r,a).mean())
        self.assertGreater(objective(r,a,'ppo'),objective(r,a,'dual'))
        self.assertEqual(objective(r,a,'dual'),objective(r,a,'trinal'))
        i = np.arange(2)
        rec = (i,(),i,i,np.zeros(2),np.ones(2),np.ones(2)*2)
        reward = np.array([-7.,8.])
        np.testing.assert_allclose(gae([rec],reward,False)[-1],reward)
        np.testing.assert_allclose(gae([rec],reward,True)[-1],[-1.,2.])

    def test_no_hidden_cards(self):
        d = deal(np.random.default_rng(42),16)
        a = Table(d)
        b = Table(d.copy())
        b.deals[:,2:] = b.deals[:,2:][:,::-1]
        def tensors(t):
            return tuple(map(torch.from_numpy,t.observe(t.options()[0])))
        for variant in ['full','vector','joint','no_history']:
            model = make_model(variant)
            p,v = model(*tensors(a))
            q,w = model(*tensors(b))
            torch.testing.assert_close(p,q)
            torch.testing.assert_close(v,w)
            self.assertTrue((p.softmax(1)[~tensors(a)[2]]==0).all())

    def test_no_history(self):
        t = Table(deal(np.random.default_rng(2),16))
        t.step(np.full(16,3),*t.options())
        c,h,m = map(torch.from_numpy,t.observe(t.options()[0]))
        net = make_model('no_history')
        x = net(c,h,m)
        h[:,0] = 0
        torch.testing.assert_close(x,net(c,h,m))

    def test_individual_hand_accounting(self):
        net = make_model('full')
        a,b = [match(net,'random',32,np.random.default_rng(6),individual=f)[0]
               for f in (True,False)]
        np.testing.assert_allclose(a.mean(0),b)
        y = np.array([[1.,0.],[-2.,4.]])
        d = summarize(y)
        self.assertEqual((d['mbb'],d['win'],d['tie']),(750.,50.,25.))


if __name__=='__main__':
    unittest.main()
