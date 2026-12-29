import unittest
import numpy as np
import torch
from pxr import Usd
from scipy.spatial.transform import Rotation

from src.build_symmetric import MODEL
from src.kinematics import Kinematics
from src.robot import load
from .audit_asset import C, attr

METRICS = {}


def reference(names, q):
    """Independent SciPy homogeneous transforms in native USD axes and both joint frames."""
    stage = Usd.Stage.Open(str(MODEL))
    transforms = {"pelvis":np.broadcast_to(np.eye(4), (len(q),4,4))}
    for i,name in enumerate(names[1:]):
        j = stage.GetPrimAtPath("/Anon/Joints/"+name+"_joint")
        parent = j.GetRelationship("physics:body0").GetTargets()[0].name
        frames = []
        for suffix in "01":
            local = np.eye(4)
            quat = attr(j,"physics:localRot"+suffix)
            local[:3,:3] = Rotation.from_quat([*quat.GetImaginary(),quat.GetReal()]).as_matrix()
            local[:3,3] = attr(j,"physics:localPos"+suffix)
            frames.append(local)
        motion = np.tile(np.eye(4),(len(q),1,1))
        if i < 31:
            motion[:,:3,:3] = Rotation.from_euler(attr(j,"physics:axis"),q[:,i:i+1]).as_matrix()
        transforms[name] = transforms[parent] @ frames[0] @ motion @ np.linalg.inv(frames[1])
    world = np.stack(list(transforms.values()),axis=1)
    return world[:,:,:3,3]@C.T, C@world[:,:,:3,:3]@C.T


class FK(unittest.TestCase):
    def test_poses(self):
        data = load()
        fk = Kinematics(data)
        limits = np.array([j["limits"] for j in data["joints"]])
        q = np.vstack([np.zeros(31),np.diag(limits[:,0]),np.diag(limits[:,1]),
                       np.random.default_rng(42).uniform(*limits.T,size=(128,31))])
        p,r = reference(fk.names,q)
        rest = np.array([data["bodies"][n]["rest"] for n in fk.names])
        np.testing.assert_allclose(p[0]+rest[0],rest,atol=1e-7)
        for dtype in [torch.float32,torch.float64]:
            angles = torch.tensor(q,dtype=dtype)
            zero = angles[:,:3]*0
            eye = torch.eye(3,dtype=dtype).expand(len(q),3,3)
            pos,rot,*_ = fk(zero,eye,zero,zero,angles,angles*0)
            err = np.linalg.norm(pos.numpy()-p,axis=-1).max()
            METRICS[str(dtype)+"_anchor_max_m"] = float(err)
            self.assertLess(err,.001)
            np.testing.assert_allclose(rot.numpy(),r,atol=2e-6)
        METRICS["poses"] = len(q)

    def test_rates_and_gradients(self):
        fk = Kinematics(load())
        q,qd = torch.randn(2,4,31,generator=torch.Generator().manual_seed(42),dtype=torch.float64)
        q.requires_grad_()
        v,w = qd[:,:3],qd[:,3:6]
        def sample(t):
            root = Rotation.from_rotvec(w.numpy()*t).as_matrix()
            return fk(t*v,torch.from_numpy(root),v,w,q+t*qd,qd)
        dt = 1e-6
        p,r,vel,omega = sample(0)
        pp,rp,*_ = sample(dt)
        pm,rm,*_ = sample(-dt)
        torch.testing.assert_close(vel,(pp-pm)/(2*dt),atol=1e-8,rtol=0)
        skew = ((rp-rm)/(2*dt)) @ r.transpose(-1,-2)
        torch.testing.assert_close(omega,skew[..., [2,0,1],[1,2,0]],atol=1e-8,rtol=0)
        def loss(a,b):
            return a.sum()+b.sum()
        grad, = torch.autograd.grad(loss(p,r),q)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs().sum(0)>0).all())
        def f(x):
            return loss(*fk(v*0,torch.eye(3,dtype=q.dtype).expand(4,3,3),v,w,x,qd)[:2])
        torch.testing.assert_close((grad*qd).sum(),(f(q+dt*qd)-f(q-dt*qd))/(2*dt),
                                   rtol=1e-6,atol=1e-7)
