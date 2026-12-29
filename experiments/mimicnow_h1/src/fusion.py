"""Joint-wise composition of frozen L5 controllers."""
import torch
from torch import nn


class FusionActor(nn.Module):
    def __init__(self, base, lookahead=6, lateral_gain=.78):
        super().__init__()
        self.base = base
        self.lookahead = lookahead
        self.lateral_gain = lateral_gain

    def forward(self, s, r, future=None):
        if future is not None:
            r = r.clone()
            r[:,1] = self.lateral_gain * future[:,1]
        out = self.base(s, r)
        u = self.base.upper(s, r)
        # Arm, neck and waist outputs must remain available during leg motion.
        for a,b in ((0,5),(11,18),(24,31)):
            out[:,a:b] = u[:,a:b]
        return out

    def bind(self, ref, frame):
        """Use current command and preview from the same timeline, clamped at the end."""
        def act(s, r):
            index = (frame + 1 + self.lookahead).clamp_max(len(ref)-1)
            return self(s, r, ref[index])
        return act
