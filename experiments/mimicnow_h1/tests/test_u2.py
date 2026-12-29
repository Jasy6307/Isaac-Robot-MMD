import unittest
import torch
from src.u2 import basis,features
from src.robot import load
from src.symmetry import Mirror
from src.mobility import generate

class U2Tests(unittest.TestCase):
    def test_mirrored_descriptors(self):
        m=Mirror(load())
        for i in (1,2,7,8):
            r=torch.tensor(generate(i)[0])
            mirrored=m("reference",r)
            torch.testing.assert_close(features(m("reference",mirrored)),features(r))
            self.assertNotEqual(features(mirrored)[-2],features(r)[-2])
    def test_constant_and_interpolation(self):
        z=torch.stack([features(torch.tensor(generate(i)[0])) for i in (1,2,3)])
        y=torch.eye(3,dtype=z.dtype)
        a=basis(z,z)
        torch.testing.assert_close(a@torch.linalg.solve(a,y),y)
        self.assertTrue((a>=0).all())
        torch.testing.assert_close(a.sum(1),torch.ones_like(a[:,0]))
