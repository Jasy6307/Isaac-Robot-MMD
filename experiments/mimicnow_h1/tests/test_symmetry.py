import sys
import unittest
import numpy as np
import torch
import yaml
from pxr import Usd, UsdSkel, UsdGeom, Vt

from src import spec
from src.build_symmetric import MODEL, S, peer, build
from src.kinematics import Kinematics
from src.robot import load, index_maps
from src.symmetry import Mirror
from .audit_asset import audit, USD, M
from .test_kinematics import METRICS


class Symmetry(unittest.TestCase):
    def test_skinning(self):
        stage = Usd.Stage.Open(str(MODEL))
        cache = UsdSkel.Cache()
        cache.Populate(UsdSkel.Root.Get(stage,"/Anon/Visual"),Usd.PrimDefaultPredicate)
        mesh = UsdGeom.Mesh.Get(stage,"/Anon/Visual/Body")
        skin = cache.GetSkinningQuery(mesh.GetPrim())
        sk = cache.GetSkelQuery(UsdSkel.Skeleton.Get(stage,"/Anon/Visual/Skeleton"))
        transforms = sk.ComputeSkinningTransforms(0)
        points = mesh.GetPointsAttr().Get()
        native = Vt.Vec3fArray(points)
        self.assertTrue(skin.ComputeSkinnedPoints(transforms,native,0))
        api = UsdSkel.BindingAPI(mesh)
        ids = np.array(api.GetJointIndicesPrimvar().Get()).reshape(len(points),-1)
        weights = np.array(api.GetJointWeightsPrimvar().Get()).reshape(ids.shape)
        for side,shoe in load()["shoes"].items():
            idx = shoe["vertices"]
            h = np.c_[np.asarray(points)[idx],np.ones(len(idx))]
            calc = np.einsum("vi,vwij,vw->vj",h,np.asarray(transforms)[ids[idx]],weights[idx])
            error = np.linalg.norm(calc[:,:3]-np.asarray(native)[idx],axis=1).max()
            METRICS[side+"_native_skin_max_m"] = float(error)
            self.assertLess(error,1e-6)

    def test_assets(self):
        original = audit(USD)
        d = audit()
        self.assertEqual(load(), d)
        self.assertEqual(MODEL.read_text(encoding="utf8"), build())
        self.assertEqual(original["mass"],d["mass"])
        self.assertEqual(original["filtered_pairs"],d["filtered_pairs"])
        for a,b in d["filtered_pairs"]:
            self.assertIn(sorted([peer(a),peer(b)]),d["filtered_pairs"])
        METRICS.update(mass_kg=d["mass"], filtered_pairs=len(d["filtered_pairs"]),
                       input_hashes=d["sha256"])
        for label,rig in [("before",original),("after",d)]:
            bodies = rig["bodies"]
            for field in ("rest","com","inertia"):
                def error(n):
                    y = M@bodies[peer(n)][field]
                    if field=="inertia":
                        y=y@M
                    return np.linalg.norm(bodies[n][field]-y)
                worst = max(map(error,bodies))
                METRICS[label+"_"+field] = float(worst)
                if label=="after":
                    self.assertLess(worst,1e-7)
        moves = {n:float(np.linalg.norm(np.array(b["rest"])-original["bodies"][n]["rest"]))
                 for n,b in d["bodies"].items()}
        METRICS["max_bind_shift_m"] = max(moves.values())
        self.assertLess(max(moves.values()),.001)
        for n,b in d["bodies"].items():
            other = d["bodies"][peer(n)]
            self.assertEqual(b["mass"],other["mass"])
            self.assertTrue(min(np.linalg.eigvalsh(b["inertia"]))>0)
            for a,c in zip(b["colliders"],other["colliders"],strict=True):
                x,y = [np.array(t["usd_local_matrix"]) for t in (a,c)]
                np.testing.assert_allclose(x[:3,3],S@y[:3,3],atol=1e-8)
                np.testing.assert_allclose(x[:3,:3],S@y[:3,:3]@S,atol=1e-7)
                for key in ("kind","height","radius","axis","size","material"):
                    self.assertEqual(a.get(key),c.get(key))
                if "ankle" in n:
                    for point in a["points_h1"].values():
                        self.assertAlmostEqual(point[2]+b["rest"][2],.003,places=7)
        for j in d["joints"]:
            k = d["joints"][j["mirror_index"]]
            for key in ("kp","kd","effort","velocity","zero"):
                self.assertEqual(j[key],k[key])
            np.testing.assert_allclose(-M@j["axis"],np.array(k["axis"])*j["mirror_sign"],atol=1e-6)
        self.assertFalse(any(m.split(".")[0] in {"mujoco","mujoco_warp","newton"} for m in sys.modules))

    def test_motion_mirror(self):
        d = load()
        fk,mirror = Kinematics(d),Mirror(d)
        order = [fk.names.index(peer(n)) for n in fk.names]
        m = torch.tensor(M)
        rng = torch.Generator().manual_seed(43)
        q,qd = torch.randn(2,128,31,generator=rng,dtype=m.dtype)
        low,high = torch.tensor([j["limits"] for j in d["joints"]],dtype=m.dtype).T
        q = low+q.sigmoid()*(high-low)
        def run(a,b):
            z = a[:,:3]*0
            return fk(z,torch.eye(3,dtype=a.dtype).expand(len(a),3,3),z,z,a,b)
        p,r,v,w = run(q,qd)
        pm,rm,vm,wm = run(mirror("action",q),mirror("action",qd))
        err = (pm-p[:,order]@m).norm(dim=-1).max()
        METRICS["mirror_max_m"] = err.item()
        self.assertLess(err.item(),1e-6)
        for a,b in [(rm,m@r[:,order]@m),(vm,v[:,order]@m),(wm,-w[:,order]@m)]:
            torch.testing.assert_close(a,b,atol=3e-6,rtol=0)

    def test_tensor_protocol(self):
        d = load()
        mirror = Mirror(d)
        self.assertEqual(spec.DIMS,dict(action=31,obs=105,state=75,reference=80,goal=77,xi=35))
        for kind,size in spec.DIMS.items():
            x = torch.arange(6*size,dtype=torch.float32).view(2,3,size)
            self.assertTrue(torch.equal(x,spec.pack(kind,**spec.split(kind,x))))
            self.assertTrue(torch.equal(x,mirror(kind,mirror(kind,x))))
        self.assertEqual(spec.convert(torch.tensor([0.,-1.,0.])).tolist(),[1.,0.,0.])
        for kind,shape in [("vector",(5,3)),("rotation",(5,3,3)),("quaternion",(5,4))]:
            x = torch.arange(np.prod(shape),dtype=torch.float64).view(shape)
            self.assertTrue(torch.equal(spec.convert(spec.convert(x,kind),kind,True),x))
        names = [j["name"] for j in d["joints"]]
        perm = names[5:]+names[:5]
        a,b = index_maps(d,perm)
        self.assertEqual([perm[i] for i in a],names)
        self.assertEqual([names[i] for i in b],perm)
        with self.assertRaises(ValueError):
            index_maps(d,names[:-1])
        cfg = yaml.safe_load((spec.BASE/"configs/h1.yaml").read_text(encoding="utf8"))
        self.assertEqual(spec.BASE/cfg["asset"], MODEL)
        self.assertEqual(cfg["physics_hz"]/cfg["decimation"],cfg["control_hz"])
        self.assertEqual(cfg["hold_steps"],2*cfg["control_hz"])
        self.assertEqual(cfg["control_hz"],30)
