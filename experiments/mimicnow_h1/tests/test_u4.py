import unittest
import numpy as np
import torch
from src.u4_ik import select,tensor,fk
from src.u4_check import dynamics,collisions
from src.motion_library import geometry
from src.mobility import generate

class U4Tests(unittest.TestCase):
    def test_bounds(self):
        for n in (60,121,144):
            a,b=select(np.zeros((n,18,3)),np.zeros((n,2)))
            self.assertEqual(b,min(120,n-1))
            self.assertLess(a+b,n)

    def test_ground_and_flight(self):
        torch.set_num_threads(1)
        x=generate(1)[0][:6].copy()
        x[:]=x[0]
        p,r,_,_=fk(*[tensor(a) for a in (x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:15],x[:,15:18],x[:,18:49],x[:,49:])])
        p=p.numpy()
        r=r.numpy()
        feet=geometry(x)[2]
        self.assertTrue(dynamics(p,r,feet).all())
        self.assertFalse(dynamics(p,r,feet+.5).any())
        depth,_,n=collisions(p,r)
        self.assertEqual(n,87)
        self.assertEqual(depth.max(),0)
        p[:,fk.names.index('left_ankle_roll')]=p[:,fk.names.index('right_ankle_roll')]
        self.assertGreater(collisions(p,r)[0].min(),10)
