import unittest
import numpy as np
import torch
from src.u41 import Actor,table,obs,errors,NA

class U41Test(unittest.TestCase):
    def setUp(self):
        x=np.zeros((75,80),np.float32)
        x[:,2]=.92
        x[:,[3,7,11]]=1
        x[:15,12]=.03
        x[:15,49:80]=.2
        x[:15,0]=np.arange(15)*.001
        self.row=torch.tensor(table(x))
    def test_velocity_boundaries(self):
        y=self.row
        prev=torch.zeros(len(y),NA)
        s=y[:,80:155]
        o=obs(s,y,prev)
        self.assertEqual(o.shape,(75,218))
        a=Actor(218)
        self.assertTrue(torch.allclose(a.command(prev,prev,y)[0],y[:,18:49]+y[:,49:80]*a.lead))
        # Runtime command rows contain only 80 reference columns.
        self.assertTrue(torch.equal(a.command(prev,prev,y)[0],a.command(prev,prev,y[:,:80])[0]))
        self.assertEqual(a(o).shape,(75,15))
    def test_state_error(self):
        y=self.row
        r,t=errors(y[:,80:155],y)
        self.assertEqual(r.abs().max(),0.)
        self.assertEqual(t.abs().max(),0.)
        self.assertTrue(torch.isfinite(y).all())
    def test_heading(self):
        y=self.row.clone()
        y[:,3:12]=torch.tensor([0.,-1.,0.,1.,0.,0.,0.,0.,1.])
        s=y[:,80:155].clone()
        s[:,3:7]=torch.tensor([.5**.5,0.,0.,.5**.5])
        s[:,1]+=.1
        err,tilt=errors(s,y)
        self.assertLess(tilt.abs().max(),1e-6)
        self.assertTrue(torch.allclose(err[:,0,0],torch.full((75,),.1)))
