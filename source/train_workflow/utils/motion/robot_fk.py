"""Joint-anchor FK shared by training, validation, and replay framing."""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation


def sole_collision_spheres(stage, links):
    """Return active sphere centres in ankle link coordinates and radii in metres."""
    from pxr import Usd, UsdGeom, UsdPhysics

    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    cache = UsdGeom.XformCache()
    feet = []
    for name in links:
        link = bodies[name]
        inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(link)).T)
        spheres = []
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            matrix = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
            basis = matrix[:3, :3]
            if not prim.IsA(UsdGeom.Sphere) or not np.allclose(basis.T @ basis, np.eye(3), atol=1.e-6):
                raise ValueError(f"Expected an unscaled G1 sole sphere at {prim.GetPath()}")
            spheres.append([*matrix[:3, 3], UsdGeom.Sphere(prim).GetRadiusAttr().Get()])
        if len(spheres) != 4 or not np.isfinite(spheres).all() or any(s[3] <= 0 for s in spheres):
            raise ValueError(f"Expected four valid G1 sole collision spheres on {name}")
        feet.append(spheres)
    values = np.asarray(feet)
    return values[..., :3], values[..., 3]


@lru_cache(maxsize=8)
def _chain(usd_path, links):
    from source.train_workflow.utils.retarget.upper_body_ik import read_joints

    by_child = {joint.child: joint for joint in read_joints(usd_path)}
    ordered = {}
    for link in links or by_child:
        chain, pending = [], set()
        while link != "pelvis" and link not in ordered:
            if link in pending or link not in by_child:
                raise ValueError(f"Disconnected dance robot link: {link} ({usd_path})")
            pending.add(link)
            joint = by_child[link]
            chain.append(joint)
            link = joint.parent
        ordered.update((joint.child, joint) for joint in reversed(chain))
    return tuple(ordered.values())


def robot_fk(usd_path, names, q, *, links=()):
    """Return link rotations and translations in the pelvis frame."""
    indices = {name: i for i, name in enumerate(names)}
    rotations = {"pelvis": np.broadcast_to(np.eye(3), (len(q), 3, 3))}
    positions = {"pelvis": np.zeros((len(q), 3))}
    for joint in _chain(str(usd_path), tuple(links)):
        parent_r = rotations[joint.parent]
        r = parent_r @ joint.r0
        if joint.axis is not None:
            if joint.name not in indices:
                raise ValueError(f"Motion missing robot joint: {joint.name}")
            r = r @ Rotation.from_rotvec(q[:, indices[joint.name], None] * joint.axis).as_matrix()
        r = r @ joint.r1.T
        rotations[joint.child] = r
        positions[joint.child] = positions[joint.parent] + parent_r @ joint.p0 - r @ joint.p1
    return rotations, positions
