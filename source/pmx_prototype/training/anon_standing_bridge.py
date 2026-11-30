"""Train standing waist, leg and arm corrections over a qualified recovery actor."""

import torch

from anon_lateral_actor import LateralRecoveryActor
from anon_recovery_actor import StandingBalanceCorrection


class StandingBridgeCorrection(StandingBalanceCorrection):
    def __init__(self, obs_size, joints, reference):
        super().__init__(obs_size,joints)
        self.reference = reference.requires_grad_(False)

    def forward(self, raw: torch.Tensor, normalized: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        protected = self.reference(raw,normalized,base)
        return self.apply_balance(raw,normalized,protected)


class StandingBridgeActor(LateralRecoveryActor):
    def __init__(self, obs, obs_groups, obs_set, output_dim, recovery, **kwargs):
        super().__init__(obs,obs_groups,obs_set,output_dim,recovery,**kwargs)
        joints = recovery['standing_fullbody_indices']
        if len(joints) != 23 or len(set(joints)) != 23 or not all(0 <= index < 31 for index in joints):
            raise ValueError('Expected waist, leg, shoulder and elbow indices')
        self.correction = StandingBridgeCorrection(self.obs_dim,joints,self.correction)
