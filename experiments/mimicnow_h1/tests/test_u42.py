import unittest
import numpy as np
import torch
from u42_compare import moving_samples, moving_summary
from src.u42 import brake_mask, prepare, signals, foot_reward, foot_diagnostics
from src.u41 import table, Actor, NA, obs
class U42Tests(unittest.TestCase):
    def setUp(self):
        self.x=x=np.zeros((81,80),np.float32)
        x[:,2]=.92
        x[:,[3,7,11]]=1.
        x[:8,12]=.5
    def test_brake(self):
        self.assertEqual(np.where(brake_mask(self.x))[0].tolist(),list(range(8,14)))
        y,p,m=prepare(self.x)
        self.assertTrue(np.array_equal(table(self.x),y[:,:283]))
        self.assertEqual(y.shape,(81,315))
        self.assertEqual(p.shape,(81,2,4,3))
        self.assertTrue(np.isfinite(y).all())
        y=torch.tensor(y)
        z=obs(y[:,80:155],y,torch.zeros(81,NA))
        self.assertEqual(z.shape,(81,250))
        self.assertEqual(Actor(250)(z).shape,(81,15))
    def test_contact_penalty(self):
        p=torch.zeros(4,2,4,3)
        r=p.clone()
        r[:,1,:,2]=.045
        f=torch.zeros(4,2)
        f[:,0]=200.
        near=torch.ones(4,2,4,dtype=torch.bool)
        slip=r.clone()
        slip[:,0,:,0]+=.02
        v=torch.zeros(4)
        b=torch.ones(4,dtype=torch.bool)
        def loss(s,x):return foot_reward(s,f,r,r,near,x,b)[0]
        for w,x in [(p,v),(slip,v),(r,v+.25)]:
            self.assertTrue((loss(w,x)>loss(r,v)).all())
        _,_,_,mask,_,_,_=signals(slip,f,r,r,near&False)
        self.assertFalse(mask.any())
    def test_prefix(self):
        trace=dict(sole=torch.zeros(12,1,2,4,3),contact=torch.zeros(12,1,4,2,3),
                   s1=torch.zeros(12,1,75))
        trace['contact'][:,:,:,0,2]=100.
        trace['sole'][:,:,1,:,2]=.02
        trace['sole'][:,0,0,:,0]=torch.arange(12)[:,None]*.01
        trace['s1'][:,:,7]=.125
        target=np.zeros((len(self.x),2,4,3))
        target[:,1,:,2]=.04
        stats=foot_diagnostics(trace,self.x,target)
        self.assertEqual(stats['actual_clear_in_swing'],12)
        self.assertEqual(stats['brake_frames'],5)
        self.assertAlmostEqual(stats['brake_mps'],.125)
        self.assertAlmostEqual(stats['close_contact_mps'],.30,places=5)
        self.assertIsNone(stats['hold_entry_mps'])
    def test_slip_excludes_hold_and_touchdown(self):
        trace=dict(sole=torch.zeros(8,1,2,4,3),contact=torch.zeros(8,1,4,2,3))
        trace['contact'][1:,:,:,0,2]=100.
        trace['sole'][:,0,0,:,0]=torch.tensor([0.,.3,.301,.302,.303,.40,.41,.42])[:,None]
        trace['sole'][2,0,0,0,2]=.02
        samples=moving_samples(trace,5)
        self.assertEqual(len(samples),10)
        self.assertTrue(np.allclose(samples,.03,atol=1.e-6))
        self.assertEqual(moving_summary([samples])['fast_samples'],0)
        self.assertEqual(moving_summary([moving_samples(trace,8)])['fast_samples'],12)
