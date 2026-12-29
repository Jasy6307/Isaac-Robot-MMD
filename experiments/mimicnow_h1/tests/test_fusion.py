import unittest
import torch
from src.fusion import FusionActor
from src.lower_policy import ExtendedActor
from src.lower import reference


class TestFusion(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.base = ExtendedActor().eval()
        self.actor = FusionActor(self.base).eval()

    def test_upper_regression(self):
        for level in range(3):
            r = reference(level, "cpu")
            s = torch.zeros(len(r), 75)
            torch.testing.assert_close(self.actor(s, r, r), self.base(s, r))

    def test_combination(self):
        r = reference(5, "cpu")[1:60]
        r[:, 29] = -1.2
        s = torch.zeros(len(r),75)
        future = reference(5, "cpu")[7:66]
        original = r.clone()
        a = self.actor(s, r, future)
        torch.testing.assert_close(original, r)
        upper = self.base.upper(s, original)
        adjusted = original.clone()
        adjusted[:,1] = .78 * future[:,1]
        lower = self.base(s, adjusted)
        for i in range(31):
            expected = lower if 5 <= i < 11 or 18 <= i < 24 else upper
            torch.testing.assert_close(a[:,i], expected[:,i])

    def test_preview_per_environment(self):
        ref = reference(5, "cpu")
        frames = torch.tensor([8, 100, len(ref)-2])
        s = torch.zeros(3,75)
        r = ref[frames+1]
        action = self.actor.bind(ref, frames)
        torch.testing.assert_close(action(s,r), self.actor(s,r,ref[[15,107,-1]]))
        frames.zero_()
        torch.testing.assert_close(action(s,r), self.actor(s,r,ref[[7,7,7]]))
