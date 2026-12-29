import unittest
import torch

from src.lower import reference
from src.lower_policy import ExtendedActor
from src.robot import load


class Lower(unittest.TestCase):
    def test_alternation(self):
        for i,steps in enumerate((240,300,360),3):
            ref = reference(i,"cpu")
            self.assertEqual(ref.shape,(steps+1,80))
            self.assertTrue(torch.equal(ref[-61:],ref[0].expand(61,-1)))
            lo,hi = torch.tensor([j["limits"] for j in load()["joints"]]).T
            self.assertTrue(((ref[:,18:49]>=lo)&(ref[:,18:49]<=hi)).all())
        knees = ref[:,[26,39]]
        lifted = knees>.2
        self.assertFalse((lifted[:,0]&lifted[:,1]).any())
        order = ((~lifted[:-1]) & lifted[1:]).nonzero()[:,1].tolist()
        self.assertEqual(order,[1,0,1,0])

    def test_preserve_previous_tasks(self):
        model = ExtendedActor()
        for level in range(3):
            r = reference(level,"cpu")
            state = torch.randn(len(r),75)
            torch.testing.assert_close(model(state,r),model.upper(state,r),rtol=0,atol=0)
