"""Static OpenUSD audit. Run as python -m tests.audit_asset from the H1 directory."""
import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdSkel

from src.spec import BASE
from src.build_symmetric import MODEL

ROOT = BASE.parents[1]
ASSET = ROOT / "output/anon_physical_v4_plagenhoef_female_v1"
USD = ASSET / "anon_physical.usda"
VISUAL = ROOT / "output/pmx_prototype/character.usdc"
C = np.array([[0.,-1,0],[1,0,0],[0,0,1]])
M = np.diag([1.,-1,1])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def hashes():
    return {str(p.relative_to(ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (USD, ASSET/"manifest.json", ASSET/"rig.usda", VISUAL)}


def attr(p, name):
    a = p.GetAttribute(name).Get()
    check(a is not None, f"{p.GetPath()} {name}")
    return a


def rot(q):
    return np.stack([q.GetNormalized().Transform(tuple(v)) for v in np.eye(3)], axis=1)


def targets(p, name):
    return [t.name for t in p.GetRelationship(name).GetTargets()]


def shoes(stage):
    sk = UsdSkel.Skeleton.Get(stage, "/Anon/Visual/Skeleton")
    mesh = UsdGeom.Mesh.Get(stage, "/Anon/Visual/Body")
    binding = UsdSkel.BindingAPI(mesh)
    names = [unicodedata.normalize("NFKC", s) for s in sk.GetJointNamesAttr().Get()]
    bind = np.array(sk.GetBindTransformsAttr().Get())
    pts = np.array(mesh.GetPointsAttr().Get())
    ids = np.array(binding.GetJointIndicesPrimvar().Get()).reshape(len(pts), -1)
    weights = np.array(binding.GetJointWeightsPrimvar().Get()).reshape(ids.shape)
    result = {}
    for side, prefix, sign in [("left","左",1),("right","右",-1)]:
        ankle = bind[names.index(prefix+"足首"),3,2]
        region = (pts[:,0]*sign > 0) & (pts[:,2] < ankle+.005)
        leg = [i for i,n in enumerate(names) if n.startswith(prefix) and ("足" in n or "ひざ" in n)]
        chosen = np.flatnonzero(region & ((np.isin(ids, leg)*weights).sum(1) >= .99))
        check(len(chosen) == 200, side+" shoe mask")
        result[side] = dict(vertices=chosen.tolist(), excluded=int(region.sum()-len(chosen)),
                            min_bind_z=float(pts[chosen,2].min()))
    return result


def collider(p):
    mat = np.array(UsdGeom.Xformable(p).GetLocalTransformation()).T
    shape = dict(kind=p.GetTypeName(), usd_local_matrix=mat.tolist(),
                 material=targets(p,"material:binding:physics"))
    check(p.HasAPI(UsdPhysics.CollisionAPI) and attr(p,"physics:collisionEnabled"), "collision")
    if p.IsA(UsdGeom.Cube):
        size = attr(p,"size")
        shape["size"] = size
        shape["dims_usd"] = (np.linalg.norm(mat[:3,:3],axis=0)*size).tolist()
        # H1 foot points relative to ankle, rigid lower face of the box.
        if "ankle" in str(p.GetPath()):
            np.testing.assert_allclose(shape["dims_usd"], [.095,.23,.07])
            points = {k:(C @ (mat @ (np.array([0,y,-.5,0])*size+[0,0,0,1]))[:3]).tolist()
                      for k,y in [("heel",.5),("forefoot",-.25),("toe",-.5)]}
            shape["points_h1"] = points
    else:
        check(p.IsA(UsdGeom.Capsule), "unexpected collider")
        shape.update({k:attr(p,k) for k in ("axis","height","radius")})
        check(min(shape["height"],shape["radius"]) > 0, "capsule dimensions")
    return shape


def audit(usd=MODEL):
    before = hashes()
    d = json.loads((ASSET/"manifest.json").read_text(encoding="utf8"))
    s = Usd.Stage.Open(str(usd))
    check(UsdGeom.GetStageMetersPerUnit(s)==1 and UsdGeom.GetStageUpAxis(s)=="Z", "units")
    check(d["forward_axis"]=="-Y" and not d["fixed_base"], "root")
    check(attr(s.GetDefaultPrim(),"physxArticulation:enabledSelfCollisions"), "self collisions")
    bodies, pairs = {}, set()
    for p in s.GetPrimAtPath("/Anon/Bodies").GetChildren():
        n = p.GetName()
        b = d["links"][n]
        check(p.HasAPI(UsdPhysics.RigidBodyAPI) and not attr(p,"physics:kinematicEnabled"), n)
        xf = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        np.testing.assert_allclose(xf[:3,:3],np.eye(3),atol=1e-7)
        tolerance = 1e-7 if usd == USD else .001
        np.testing.assert_allclose(xf[:3,3],np.array(b["origin"])+[0,0,d["lift"]],atol=tolerance,rtol=0)
        mass = attr(p,"physics:mass")
        moment = np.array(attr(p,"physics:diagonalInertia"))
        check(mass > 0 and abs(mass-b["mass"])<1e-5 and min(moment)>0, n+" inertia")
        principal = C @ rot(attr(p,"physics:principalAxes"))
        bodies[n] = dict(mass=mass, rest=(C@xf[:3,3]).tolist(),
                         com=(C@attr(p,"physics:centerOfMass")).tolist(),
                         inertia=(principal@np.diag(moment)@principal.T).tolist(),
                         principal_moments=moment.tolist(), principal_axes=principal.tolist(),
                         colliders=[collider(a) for a in p.GetChildren() if a.HasAPI(UsdPhysics.CollisionAPI)])
        for other in targets(p,"physics:filteredPairs"):
            check(other in d["links"] and other!=n, "filtered pair")
            pairs.add(tuple(sorted([n,other])))
    total = sum(b["mass"] for b in bodies.values())
    check(len(bodies)==35 and abs(total-d["total_mass_kg"])<1e-5 and abs(total-50.64)<1e-5, "mass")
    check(sum(len(b["colliders"]) for b in bodies.values())==15, "collider count")
    joints, fixed = [], []
    js = s.GetPrimAtPath("/Anon/Joints")
    check(len(js.GetChildren())==34, "joint count")
    expected = d["joints"]+[dict(name=k+"_joint",child=k,parent=v) for k,v in d["fixed_parents"].items()]
    for row in expected:
        n = row["name"]
        p = js.GetChild(n)
        for i, field in enumerate(("parent","child")):
            check(targets(p,"physics:body"+str(i))==[row[field]], n+" "+field)
        check(not attr(p,"physics:collisionEnabled"), n+" adjacent collision")
        a,b = [rot(attr(p,"physics:localRot"+i)) for i in "01"]
        np.testing.assert_allclose(a,b,atol=1e-7)
        np.testing.assert_allclose(attr(p,"physics:localPos1"),0)
        off = C@attr(p,"physics:localPos0")
        j = dict(name=n,parent=row["parent"],child=row["child"],offset=off.tolist())
        if p.IsA(UsdPhysics.FixedJoint):
            fixed.append(j)
            continue
        check(p.IsA(UsdPhysics.RevoluteJoint), n)
        token = attr(p,"physics:axis")
        check(token==row["axis"],n+" axis")
        axis = C@a[:, "XYZ".index(token)]
        axis /= np.linalg.norm(axis)
        limits = [attr(p,"physics:"+k+"Limit") for k in ("lower","upper")]
        np.testing.assert_allclose(limits,row["limits_deg"])
        drive = "drive:angular:physics:"
        check(attr(p,drive+"type")=="force" and attr(p,drive+"targetPosition")==0,n+" zero")
        kp,kd = [float(np.rad2deg(attr(p,drive+k))) for k in ("stiffness","damping")]
        effort = attr(p,drive+"maxForce")
        np.testing.assert_allclose([kp,kd,effort],[row["stiffness"],row["damping"],row["effort_nm"]],rtol=1e-6)
        j.update(index=len(joints), axis=axis.tolist(), usd_axis=token, limits=np.deg2rad(limits).tolist(),
                 zero=0., kp=kp,kd=kd,effort=effort,velocity=float(np.deg2rad(attr(p,"physxJoint:maxJointVelocity"))))
        joints.append(j)
    check(len(joints)==31 and len(fixed)==3,"topology")
    names = [j["name"] for j in joints]
    for j in joints:
        name = j["name"]
        other = name.replace("left_","right_") if name.startswith("left_") else name.replace("right_","left_")
        k = names.index(other)
        dot = float(np.dot(-M@j["axis"], joints[k]["axis"]))
        check(abs(dot)>.99999,name+" reflection")
        j.update(mirror_index=k,mirror_sign=1 if dot>0 else -1)
        np.testing.assert_allclose(sorted(np.array(j["limits"])*j["mirror_sign"]),joints[k]["limits"])
    mat = s.GetPrimAtPath("/Anon/FootMaterial")
    material = {k:attr(mat,"physics:"+k) for k in ("staticFriction","dynamicFriction","restitution")}
    result = dict(schema="anon-h1-v1",sha256=before,usd_to_h1=C.tolist(),mass=total,bodies=bodies,
                  joints=joints,fixed=fixed,filtered_pairs=[list(t) for t in sorted(pairs)],
                  self_collisions=True,adjacent_collision=False,material=material,shoes=shoes(s))
    check(before==hashes(),"asset changed")
    result["asset"] = usd.relative_to(ROOT).as_posix()
    result["sha256"][result["asset"]] = hashlib.sha256(usd.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    contents = json.dumps(audit(),ensure_ascii=False,indent=2,allow_nan=False)
    with (BASE/"configs/anon_v4.json").open("x",encoding="utf8") as out:
        out.write(contents+"\n")
