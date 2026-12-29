import unittest
import torch
from src.support import action,CENTER,SIGMA
from src.d20_loop import Policy

class Dummy(torch.nn.Module):
    def forward(self,s,r,f):
        return r[:,18:49]

class SupportTests(unittest.TestCase):
    def test_vector_matches_single(self):
        torch.manual_seed(123)
        net=Policy(Dummy()).eval()
        torch.nn.init.normal_(net.feedback[-2].weight)
        x=torch.randn(16,75)
        r=torch.randn(16,80)
        p=torch.tensor(CENTER)+torch.randn(16,len(CENTER))*torch.tensor(SIGMA)
        before=r.clone()
        a=action(net,x,r,r,p)
        singles=torch.cat([action(net,i[None],j[None],j[None],k[None]) for i,j,k in zip(x,r,p)])
        torch.testing.assert_close(a,singles)
        torch.testing.assert_close(r,before)
        self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(a.shape,(16,31))
