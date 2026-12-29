"""Build the H1 USD override layer. All edits target an anonymous in-memory layer."""
import os
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation
from .spec import BASE

SOURCE = BASE.parents[1]/"output/anon_physical_v4_plagenhoef_female_v1/anon_physical.usda"
MODEL = BASE/"configs/anon_h1_symmetric.usda"
S = np.diag([-1.,1,1])


def peer(n):
    if n.startswith("left_"):
        return "right_"+n[5:]
    return n.replace("right_", "left_", 1)


def matrix(q):
    return Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()


def quat(r):
    x,y,z,w = Rotation.from_matrix(r).as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x),float(y),float(z)))


def write(p, k, value):
    if not p.GetAttribute(k).Set(value):
        raise ValueError(str(p.GetPath())+k)


def avg_vector(a,b,key,cls):
    v = (np.array(a.GetAttribute(key).Get()) + S@b.GetAttribute(key).Get())/2
    write(a,key,cls(*v.tolist()))
    write(b,key,cls(*(S@v).tolist()))


def inertia(p):
    r = matrix(p.GetAttribute("physics:principalAxes").Get())
    return r @ np.diag(p.GetAttribute("physics:diagonalInertia").Get()) @ r.T


def build():
    stage = Usd.Stage.CreateInMemory()
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [SOURCE.as_posix()]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Anon"))
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    bodies = stage.GetPrimAtPath("/Anon/Bodies")
    for a in bodies.GetChildren():
        n = a.GetName()
        if n.startswith("right_"):
            continue
        b = bodies.GetChild(peer(n))
        avg_vector(a,b,"xformOp:translate",Gf.Vec3d)
        avg_vector(a,b,"physics:centerOfMass",Gf.Vec3f)
        t = (inertia(a) + S@inertia(b)@S)/2
        # Preserve the existing principal frame when already symmetric.
        if not np.allclose(inertia(a),S@inertia(b)@S,rtol=0,atol=1e-12):
            eig, axes = np.linalg.eigh(t)
            if np.linalg.det(axes)<0:
                axes[:,0] *= -1
            for p,r in ((a,axes),(b,S@axes@S)):
                write(p,"physics:diagonalInertia",Gf.Vec3f(*eig.tolist()))
                write(p,"physics:principalAxes",quat(r))
        ca,cb = a.GetChild("Collider"),b.GetChild("Collider")
        if ca:
            avg_vector(ca,cb,"xformOp:translate",Gf.Vec3d)
            if ca.IsA(UsdGeom.Capsule):
                for k in ("height","radius"):
                    val = (ca.GetAttribute(k).Get()+cb.GetAttribute(k).Get())/2
                    for p in (ca,cb):
                        write(p,k,val)
                k = "xformOp:orient"
                ra,rb = [matrix(p.GetAttribute(k).Get()) for p in (ca,cb)]
                r = Rotation.from_matrix([ra,S@rb@S]).mean().as_matrix()
                write(ca,k,quat(r))
                write(cb,k,quat(S@r@S))
    js = stage.GetPrimAtPath("/Anon/Joints")
    for j in js.GetChildren():
        def origin(i):
            target = j.GetRelationship("physics:body"+i).GetTargets()[0]
            return np.array(stage.GetPrimAtPath(target).GetAttribute("xformOp:translate").Get())
        write(j,"physics:localPos0",Gf.Vec3f(*(origin("1")-origin("0")).tolist()))
        if j.GetName().startswith("left_") and j.GetAttribute("physics:localRot0").HasAuthoredValue():
            other = js.GetChild(peer(j.GetName()))
            # These six V4 joints have local X axes. Average their directions,
            # not their arbitrary twists about X. Equal frames give identity at q=0.
            x,y = [matrix(p.GetAttribute("physics:localRot0").Get())[:,0] for p in (j,other)]
            sign = np.sign(x @ S @ y)
            axis = x + sign*S@y
            axis /= np.linalg.norm(axis)
            for p,v in ((j,axis),(other,sign*S@axis)):
                r,_ = Rotation.align_vectors(v,[1.,0.,0.])
                for k in ("physics:localRot0","physics:localRot1"):
                    write(p,k,quat(r.as_matrix()))
    rel = Path(os.path.relpath(SOURCE,MODEL.parent)).as_posix()
    return layer.ExportToString().replace(SOURCE.as_posix(),rel)


if __name__ == "__main__":
    content = build()
    with MODEL.open("x", encoding="utf8") as out:
        out.write(content)
