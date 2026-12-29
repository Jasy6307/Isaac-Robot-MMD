import unittest
import numpy as np
import torch
from src.u43 import prepare, foot_reward
from src.u42 import prepare as old_prepare, foot_reward as old_loss
from src.u41 import Actor, obs, NA
from u43_view import keys, template
from u43_compare import aggregate
from audit_groups43 import summary as group_summary
from direction43 import measures, summary
from src.pace43 import retime,brake_guide
from src.motion_library import geometry
from src.landing43 import landing_reward, landing_hint
from src.hint43 import table as hint_table
from src.robot import load
from src.symmetry import Mirror
from tempfile import TemporaryDirectory
from pathlib import Path
import json

class U43Tests(unittest.TestCase):
    def setUp(self):
        self.x=x=np.zeros((81,80),np.float32)
        x[:,2]=.92
        x[:,[3,7,11]]=1.
        x[:8,12]=.5
        x[12:18,13]=-.35
        x[16:20,17]=.2
    def test_prefix_and_tail(self):
        prev,feet,brake=old_prepare(self.x)
        new,f,b=prepare(self.x)
        np.testing.assert_array_equal(new[:,:315],prev)
        np.testing.assert_array_equal(feet,f)
        np.testing.assert_array_equal(brake,b)
        self.assertTrue(np.isfinite(new).all())
        self.assertEqual(new.shape,(81,348))
        np.testing.assert_array_equal(new[-1,-11:],new[-1,-22:-11])
        self.assertAlmostEqual(new[2,315+11+1],-.35,places=5)
        y=torch.tensor(new)
        z=obs(y[:,80:155],y,torch.zeros(81,NA))
        self.assertEqual(z.shape,(81,283))
        old=Actor(250)
        state=old.state_dict()
        state['net.0.weight']=torch.nn.functional.pad(state['net.0.weight'],(0,33))
        actor=Actor(283)
        actor.load_state_dict(state)
        torch.testing.assert_close(actor(z),old(z[:,:250]),rtol=1.e-5,atol=1.e-6)

    def test_turn_equivariance(self):
        x=self.x.copy()
        a=.86
        c,s=np.cos(a),np.sin(a)
        R=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        x[:,:3]=x[:,:3]@R.T
        x[:,3:12]=R.flatten()
        x[:,12:15]=x[:,12:15]@R.T
        y=prepare(x)[0]
        ref=prepare(self.x)[0]
        np.testing.assert_allclose(ref[:,315:],y[:,315:],atol=1.e-5)

    def test_planned_flight(self):
        p=torch.zeros(3,2,4,3)
        p[1:,:,:,2]=.06
        force=torch.zeros(3,2)
        force[2,0]=100.
        args=(p,force,p,p,torch.zeros(3,2,4,dtype=torch.bool),torch.zeros(3),torch.zeros(3,dtype=torch.bool))
        current,near=foot_reward(*args)
        old,_=old_loss(*args)
        torch.testing.assert_close(current-old,torch.tensor([0.,-.48,.16]))
        self.assertTrue(current[1]<current[2])

    def test_matched_direction(self):
        x=self.x.copy()
        x[1:5,12]=-1.
        x[5:9,12]=2.
        x[8:11,17]=1.6
        state=np.zeros((10,75))
        state[:,3]=1.
        state[:,7:9]=x[1:11,12:14]
        before,after=[measures(x,state,n) for n in [10,6]]
        self.assertEqual(len(before['turn_deg']),3)
        self.assertEqual(len(after['turn_deg']),0)
        self.assertEqual(len(after['back_dv_mps']),4)
        self.assertEqual(len(after['fast_dv_mps']),2)
        self.assertEqual(summary([after])['yaw_deg']['mean'],0.)
        self.assertIsNone(summary([after])['turn_deg']['mean'])
        state[:,3]=0
        state[:,6]=1
        reverse=measures(x,state,10)
        self.assertAlmostEqual(np.mean(reverse['yaw_deg']),180.)
    def test_pace(self):
        x=self.x.copy()
        x[:,2]-=geometry(x)[2][...,2].min()
        x[:20,12]=1.5
        x[:,0]=np.arange(len(x)).clip(max=20)*.05
        slower=retime(x,.8)
        self.assertEqual(len(slower),86)
        self.assertAlmostEqual(slower[1,12],1.2,places=6)
        np.testing.assert_array_equal(x[-61:],slower[-61:])
        np.testing.assert_array_equal(retime(x,1.),x)
        plan=brake_guide(x)
        self.assertGreater(plan[20,4],.9)
        self.assertAlmostEqual(plan[20,0],1.,places=6)
        self.assertAlmostEqual(plan[20,2],0.,places=6)
        self.assertFalse(brake_guide(self.x).any())

    def test_landing(self):
        x=self.x.copy()
        x[:,0]=np.arange(len(x)).clip(max=20)*.06
        p=np.zeros((len(x),2,4,3),np.float32)
        p[:,:,:,0]=x[:,0,None,None]-.35
        hint=landing_hint(x,p)
        self.assertEqual(hint[-1],1.)
        h=torch.tensor(np.stack([hint]*3))
        s=torch.zeros(3,75)
        s[:,0]=float(x[-1,0])
        f=torch.full((3,2),100.)
        feet=torch.tensor(p[-3:].copy())
        feet[1:,1,:,0]+=.38
        f[2,1]=0.
        bonus=landing_reward(h,torch.zeros(3),feet,f,s)
        self.assertGreater(float(bonus[1]),float(bonus[0]))
        self.assertGreater(float(bonus[1]),float(bonus[2]))
        self.assertFalse(landing_reward(h,torch.full((3,),20),feet,f,s).any())
        p[...,0]+=.35
        self.assertEqual(landing_hint(x,p)[-1],0.)
    def test_auxiliary_targets(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            case=dict(risk=-.005,feasible=.9,shift=.05,collision=0,steps=[0,40])
            (base/'candidates.json').write_text(json.dumps({'A01_1':case,'B02_0':{**case,'risk':.07}}))
            # Only the accepted target and its mirror get a training mask.
            u=np.zeros((41,NA))
            u[:,4]=9.
            np.savez(base/'A01_1.npz',x=self.x[:41],guide=u,t=np.arange(41)-20)
            hints,files=hint_table(base,['A01','B02'],[self.x]*8,80,Mirror(load()),
                     {k:dict(qa=dict(warnings=[])) for k in ['A01','B02']})
            self.assertEqual(list(files),['A01'])
            self.assertEqual(hints.shape,(8,81,16))
            self.assertAlmostEqual(float(hints[0,20,5]),3.25)
            self.assertAlmostEqual(float(hints[4,20,11].abs()),3.25)
            self.assertFalse(hints[1:4].any())
            self.assertFalse(hints[:,40:,0].any())

    def test_splits(self):
        a,b=keys('dev'),keys('new')
        self.assertEqual(len(a),54)
        self.assertEqual(len(b),16)
        self.assertTrue(set(a).isdisjoint(b))
        self.assertEqual(set(k[0] for k in b),set("HK"))
        self.assertTrue('扩充训练' in template() and 'U4.3' in template())
        self.assertIsNone(aggregate([])['pooled_slip'])

    def test_completed_and_held_are_separate(self):
        def one(n,term,passed):
            return dict(steps=n,planned=100,active_steps=40,completed_active=n>40,
                        terminated=term,passed=passed)
        trials={'a':one(30,True,False),'b':one(45,True,False),
                'c':one(100,False,False),'d':one(100,False,True)}
        g=group_summary(trials,list(trials))
        self.assertEqual((g['count'],g['active'],g['full']),(4,3,2))
        self.assertEqual((g['passed'],g['hold_falls']),(['d'],['b']))
        self.assertEqual((g['active_steps'],g['active_planned']),(150,160))
        self.assertEqual((g['measured'],g['planned']),(275,400))

    def test_viewer_stops_at_observed_frames(self):
        page=template()
        self.assertIn('i>0&&i<=clip.trial.steps',page)
        self.assertIn('v.terminated?"—":speed(v.last_xy_m)',page)
        self.assertIn('clip.trial.steps-30',page)
        self.assertIn('jump(clip.steps)',page)
        self.assertEqual(page.count('/*CLIPS*/'),1)
