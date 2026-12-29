"""Sagittal reflection in H1 (+Y left); rotations use M R M."""
import torch
from .spec import split, pack


class Mirror(torch.nn.Module):
    def __init__(self, robot):
        super().__init__()
        self.register_buffer("order", torch.tensor([j["mirror_index"] for j in robot["joints"]]))
        self.register_buffer("signs", torch.tensor([j["mirror_sign"] for j in robot["joints"]]))

    def forward(self, kind, x):
        m = x.new_tensor([1, -1, 1])
        fields = split(kind, x)
        for key, a in fields.items():
            if key in ("q", "qd", "q_error", "action", "previous", "offset"):
                fields[key] = a.index_select(-1, self.order) * self.signs
            elif key in ("p", "v", "gravity", "com"):
                fields[key] = a*m
            elif key == "omega":
                fields[key] = -a*m
            elif key == "wxyz":
                fields[key] = a*x.new_tensor([1, -1, 1, -1])
            elif key in ("relative6", "matrix"):
                fields[key] = a*(m[:,None]*m[:a.shape[-1]//3]).flatten()
            elif key != "friction":
                raise ValueError(key)
        return pack(kind, **fields)
