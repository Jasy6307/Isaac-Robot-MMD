"""All H1 vectors use SI, Z up, +X forward, +Y left. Rotations are active."""
from pathlib import Path
import torch

BASE = Path(__file__).resolve().parents[1]
N = 31
LAYOUT = {
    "action": dict(action=N),
    "obs": dict(q_error=N, qd=N, omega=3, gravity=3, previous=N, relative6=6),
    "state": dict(p=3, wxyz=4, v=3, omega=3, q=N, qd=N),
    "reference": dict(p=3, matrix=9, v=3, omega=3, q=N, qd=N),
    "goal": dict(p=3, relative6=6, v=3, omega=3, q=N, qd=N),
    "xi": dict(friction=1, offset=N, com=3),
}
DIMS = {k: sum(v.values()) for k, v in LAYOUT.items()}


def split(kind, tensor):
    sizes = LAYOUT[kind]
    return dict(zip(sizes, tensor.split(list(sizes.values()), dim=-1)))


def pack(kind, **fields):
    sizes = LAYOUT[kind]
    if fields.keys() != sizes.keys() or any(fields[k].shape[-1] != n for k, n in sizes.items()):
        raise ValueError(f"Invalid {kind} fields")
    return torch.cat([fields[k] for k in sizes], dim=-1)


def basis(x):
    return x.new_tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def convert(x, kind="vector", inverse=False):
    """USD XYZ / PhysX XYZW to H1; both world and local bases change."""
    c = basis(x)
    if inverse:
        c = c.T
    if kind == "vector":
        return x @ c.T
    if kind == "rotation":
        return c @ x @ c.T
    if kind == "quaternion":
        if inverse:
            return torch.cat((x[..., 1:] @ c.T, x[..., :1]), -1)
        return torch.cat((x[..., 3:], x[..., :3] @ c.T), -1)
    raise ValueError(kind)


def rotation6(r):
    """First two columns flattened in row-major order, as in MimicNow."""
    return r[..., :, :2].flatten(-2)
