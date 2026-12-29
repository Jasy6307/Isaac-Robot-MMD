import unittest
import torch
from src.c_reference import reference
from src.c_models import Actor, World, critic, sample
from src.robot import load


class Curriculum(unittest.TestCase):
    def test_time_and_limits(self):
        low,high = torch.tensor([j["limits"] for j in load()["joints"]]).T
        for level,length in enumerate([210,240,300]):
            r = reference(level,"cpu")
            self.assertEqual(r.shape,(length+1,80))
            self.assertTrue((r[-61:]==r[0]).all())
            self.assertTrue(((r[:,18:49]>=low)&(r[:,18:49]<=high)).all())
            self.assertTrue(torch.isfinite(r).all())

    def test_contiguous_window(self):
        timeline = torch.arange(100)[:,None]*10+torch.arange(4)
        windows = sample([dict(s=timeline)],20,128)["s"]
        self.assertTrue((windows.diff(dim=0)==10).all())

    def test_imagination_grad(self):
        s = torch.zeros(4,75)
        s[:,3] = 1.
        actor = Actor()
        wm = World().requires_grad_(False)
        v = critic().requires_grad_(False)
        r = reference(1,"cpu")[60:64]
        a = actor(s,r)
        y = wm(s,a)
        v(torch.cat([y,r[:,18:]],1)).sum().backward()
        grad = actor.feedback[-2].weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.norm()>0)
