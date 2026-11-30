"""Check spatial force integration and the isolated standing action path."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import source_layout
from anon_recovery_actor import StandingBalanceCorrection
from anon_standing_push import LoadedStandingSteps, StandingPushMix


class StandingPushTests(unittest.TestCase):
    def test_spatial_force_matches_a_mass_normalized_impulse_and_expires(self):
        count, hz = 100, 120
        force_trace = []
        robot = SimpleNamespace(max_links=1,apply_forces_and_torques_at_position=lambda force,*args:
                                force_trace.append(force[:,0].clone()))
        env = SimpleNamespace(cfg=dict(physics_hz=hz),num_envs=count,device='cpu',robot=robot,
                              ids=torch.arange(count),root=torch.tensor([[0.,0.,0.,0.,0.,0.,1.]]*count))
        mass = torch.full((count,),50.)
        settings = dict(diagonal_fraction=.5,vertical_fraction=.5,vertical_max_m_s=.25,waveforms={'hold_025':1.})
        mix = StandingPushMix(env,mass,0,settings)
        rng = torch.Generator().manual_seed(7)
        def sample(ids, interval=(0.,1.)):
            return interval[0]+(interval[1]-interval[0])*torch.rand(len(ids),generator=rng)
        strength = mix.begin(env.ids,torch.full((count,),.7),torch.linspace(0.,2*math.pi,count),sample)
        for _ in range(34):
            mix.apply()
        impulse = torch.stack(force_trace).sum(0)/(mass[:,None]*hz)
        torch.testing.assert_close(impulse.norm(dim=1),strength)
        self.assertLessEqual(float(impulse[:,2].abs().max()),.250001)
        self.assertTrue((impulse[:,2]>0).any() and (impulse[:,2]<0).any())
        self.assertEqual(torch.count_nonzero(torch.stack(force_trace[30:])),0)

    def test_only_standing_actions_receive_a_residual(self):
        axes = list(range(23))
        correction = StandingBalanceCorrection(248,axes)
        correction.residual[-1].bias.data.fill_(.25)
        raw = torch.zeros((2,248))
        raw[:,0] = .25
        raw[1,9] = .2
        base = torch.randn(2,31)
        actual = correction(raw,raw,base)
        self.assertGreater(float((actual[0,:23]-base[0,:23]).abs().max()),0.)
        torch.testing.assert_close(actual[0,23:],base[0,23:],rtol=0.,atol=0.)
        torch.testing.assert_close(actual[1],base[1],rtol=0.,atol=0.)

    def test_late_step_receives_credit_only_after_loading_and_braking(self):
        steps = LoadedStandingSteps(torch.tensor([50.]),1/30)
        active = torch.tensor([True])
        age = torch.tensor([2.6])
        quality = torch.ones(1,2)
        loaded = torch.tensor([[300.,0.]])
        args = (active,age,torch.tensor([[True,False]]),quality,torch.tensor([.45]))
        self.assertEqual(float(steps.reward(*args,loaded)[0]),0.)
        follow = (active,age,torch.zeros(1,2,dtype=torch.bool),quality,torch.tensor([.31]))
        self.assertGreater(float(steps.reward(*follow,loaded)[0]),0.)
        self.assertEqual(int(steps.paid.item()),1)


if __name__ == '__main__':
    unittest.main()
