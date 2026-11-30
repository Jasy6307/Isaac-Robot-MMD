"""Keep the fitted walk/run policy fixed outside moving right turns."""

import copy

import torch
from rsl_rl.models import MLPModel
from torch import nn


def _smoothstep(progress: torch.Tensor) -> torch.Tensor:
    progress = progress.clamp(0.0, 1.0)
    return progress.square() * (3.0 - 2.0 * progress)


def blend_right_turn(
    observation: torch.Tensor, base: torch.Tensor, turn: torch.Tensor
) -> torch.Tensor:
    # The unified observation has requested forward/lateral speed and planned yaw.
    forward = _smoothstep((observation[:, 9:10] - 0.65) / 0.25)
    right_yaw = _smoothstep((-observation[:, 11:12] - 0.06) / 0.18)
    low_lateral = _smoothstep((0.25 - observation[:, 10:11].abs()) / 0.18)
    weight = forward * right_yaw * low_lateral
    return torch.where(weight > 0.0, torch.lerp(base, turn, weight), base)


class RightTurnActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, distribution_cfg=None, **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim, distribution_cfg=distribution_cfg, **kwargs)
        if self.obs_dim != 248 or output_dim != 31 or self.obs_groups != ["policy"]:
            raise ValueError("The right-turn actor requires the unified 248-channel Anon policy observation")
        self.requires_grad_(False)
        self.turn = MLPModel(obs, obs_groups, obs_set, output_dim, **kwargs)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        base = self.mlp(self.get_latent(obs, masks, hidden_state))
        turn = self.turn(obs, masks, hidden_state)
        output = blend_right_turn(obs["policy"], base, turn)
        if self.distribution is None:
            return output
        if stochastic_output:
            self.distribution.update(output)
            return self.distribution.sample()
        return self.distribution.deterministic_output(output)

    def update_normalization(self, obs):
        # The fitted policies use fixed observation statistics.
        pass

    def as_jit(self):
        return RightTurnExport(self)

    def as_onnx(self, verbose=False):
        return RightTurnExport(self)


class RightTurnExport(nn.Module):
    is_recurrent = False

    def __init__(self, actor):
        super().__init__()
        self.normalizer = copy.deepcopy(actor.obs_normalizer)
        self.base = copy.deepcopy(actor.mlp)
        self.turn = actor.turn.as_jit()
        self.output = actor.distribution.as_deterministic_output_module() if actor.distribution else nn.Identity()

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        base = self.base(self.normalizer(observation))
        return self.output(blend_right_turn(observation, base, self.turn(observation)))

    def get_dummy_inputs(self):
        return (torch.zeros(1, 248),)

    @property
    def input_names(self):
        return ["obs"]

    @property
    def output_names(self):
        return ["actions"]

    @torch.jit.export
    def reset(self) -> None:
        pass
