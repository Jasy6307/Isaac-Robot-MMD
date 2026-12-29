"""Publish one PhysX pose to multiple identical Anon USD skeletons."""
import numpy as np
from scipy.spatial.transform import Rotation


class SharedPose:
    def __init__(self, bridges):
        b = bridges[0]
        for other in bridges[1:]:
            for attr in ("parents", "rest", "indices", "origins"):
                if not np.array_equal(getattr(b, attr), getattr(other, attr)):
                    raise ValueError("Different rig transforms cannot share an animation pose")
        self.ids = b.indices
        self.offsets = b.rest - b.origins
        parents = np.asarray(b.parents)
        self.child = np.flatnonzero(parents >= 0)
        self.parent = parents[self.child]
        self.attrs = [(v.anim.CreateTranslationsAttr(), v.anim.CreateRotationsAttr()) for v in bridges]

    def local_pose(self, transforms):
        links = transforms[self.ids]
        rot = Rotation.from_quat(links[:, 3:])
        wp = links[:, :3] + rot.apply(self.offsets)
        wq = rot.as_quat()
        lp, lq = wp.copy(), wq.copy()
        inv = Rotation.from_quat(wq[self.parent]).inv()
        lp[self.child] = inv.apply(wp[self.child] - wp[self.parent])
        lq[self.child] = (inv * Rotation.from_quat(wq[self.child])).as_quat()
        return lp.astype(np.float32), lq.astype(np.float32)

    def update(self, transforms):
        from pxr import Vt
        lp, lq = self.local_pose(transforms)
        xyz = Vt.Vec3fArray.FromNumpy(lp)
        quat = Vt.QuatfArray.FromNumpy(lq)
        for pos, ori in self.attrs:
            pos.Set(xyz)
            ori.Set(quat)
