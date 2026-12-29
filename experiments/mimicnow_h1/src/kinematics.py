"""Differentiable link poses and world velocities in H1 coordinates."""
import torch
from .spec import N


class Kinematics(torch.nn.Module):
    def __init__(self, robot):
        super().__init__()
        self.names = ["pelvis"]
        joints = robot["joints"] + robot["fixed"]
        self.parents = []
        for j in joints:
            self.parents.append(self.names.index(j["parent"]))
            self.names.append(j["child"])
        axes = torch.tensor([j["axis"] for j in robot["joints"]], dtype=torch.float64)
        x, y, z = axes.unbind(-1)
        o = torch.zeros_like(x)
        k = torch.stack([o,-z,y,z,o,-x,-y,x,o], -1).reshape(N,3,3)
        self.register_buffer("skew", k)
        self.register_buffer("axes", axes)
        self.register_buffer("offsets", torch.tensor([j["offset"] for j in joints], dtype=k.dtype))

    def forward(self, p, r, v, w, q, qd):
        """Inputs (...,3), (...,3,3), (...,3), (...,3), (...,31), (...,31)."""
        if q.shape[-1] != N or qd.shape != q.shape:
            raise ValueError("Expected 31 axes")
        k = self.skew.to(q)
        offsets, axes = self.offsets.to(q), self.axes.to(q)
        theta = q[..., None, None]
        eye = torch.eye(3, device=q.device, dtype=q.dtype)
        dr = eye + theta.sin()*k + (1-theta.cos())*(k @ k)
        pos, rot, vel, omg = [p], [r], [v], [w]
        for i, parent in enumerate(self.parents):
            rp = rot[parent]
            d = rp @ offsets[i]
            pos.append(pos[parent] + d)
            vel.append(vel[parent] + torch.linalg.cross(omg[parent], d))
            if i < N:
                rot.append(rp @ dr[..., i, :, :])
                omg.append(omg[parent] + (rp @ axes[i])*qd[..., i:i+1])
            else:
                rot.append(rp)
                omg.append(omg[parent])
        return (torch.stack(pos, -2), torch.stack(rot, -3),
                torch.stack(vel, -2), torch.stack(omg, -2))
