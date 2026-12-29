import unittest
import torch
import numpy as np
from src.u3 import timing_action
from src.d20_loop import Policy
from tests.test_support import Dummy
from src.mobility import from_events,load

class TimingTests(unittest.TestCase):
    def test_ankle_gate(self):
        net=Policy(Dummy()).eval()
        s=torch.zeros(3,75)
        r=torch.zeros(3,80)
        r[:,39]=torch.tensor([.2,.605,.8])
        p=torch.zeros(1,40)
        p[:,34]=.02
        p[:,38]=-.01
        delta=timing_action(net,s,r,r,p)-timing_action(net,s,r,r,p[:,:32])
        want=torch.zeros_like(delta)
        want[:,9]=torch.tensor([0,.01,.02])
        want[:,10]=-.5*want[:,9]
        torch.testing.assert_close(delta,want)

    def test_lift_speed(self):
        data=load()
        rest=np.array([data['bodies'][s+'_ankle_roll']['rest'] for s in ('left','right')])
        rest[:,2]-=.003
        ev=dict(foot=1,start=42,end=76,xy=rest[1,:2],yaw=0.)
        def ref(**kw):
            return from_events(2,data,rest,[dict(ev,**kw)])[0]
        np.testing.assert_array_equal(ref(),ref(lift_frames=14))
        self.assertGreater(np.abs(ref(lift_frames=12)[:,70]).max(),np.abs(ref(lift_frames=16)[:,70]).max())
        with self.assertRaises(ValueError):ref(lift_frames=18)
