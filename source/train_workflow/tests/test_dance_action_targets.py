"""Exercise the dance action lifecycle without starting Isaac Sim."""

import ast
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch


class FrozenActionStub:
    def __init__(self, cfg, env):
        self.cfg = cfg
        self._env = env
        self._asset = env.asset
        self.device = "cpu"
        self.action_dim = 2
        self._joint_ids = torch.tensor([0, 2])
        self._reference_only_joint_ids = torch.tensor([1])
        self._frozen_action_cols = torch.empty(0, dtype=torch.long)

    def process_actions(self, actions):
        self._raw_actions = actions.clone()
        self._processed_actions = actions.clone()

    def reset(self, env_ids=None):
        self._raw_actions[env_ids] = 0

    @property
    def processed_actions(self):
        return self._processed_actions

    def _get_reference_joint_targets_all(self):
        return self._env.reference

    def _get_reference_joint_targets(self):
        return self._env.reference[:, self._joint_ids]

    def _scaled_raw_action(self, columns):
        return self._raw_actions[:, columns]

    def _apply_root_reference(self):
        self._env.root_updates += 1


def set_position(asset, target, *, joint_ids):
    asset.position[:, joint_ids] = target
    asset.writes += 1


source = Path(__file__).resolve().parents[3] / "source/my_task/mdp/actions.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
action, = (node for node in tree.body if isinstance(node, ast.ClassDef)
           and node.name == "ReferenceResidualJointPositionAction")
namespace = dict(
    torch=torch, Sequence=Sequence, ReferenceFrozenJointPositionAction=FrozenActionStub,
    JointPositionAction=FrozenActionStub, sim_compat=SimpleNamespace(set_joint_position_target=set_position),
)
exec(compile(ast.Module(body=[action], type_ignores=[]), str(source), "exec"), namespace)


class DanceActionTargetsTests(unittest.TestCase):
    def test_position_targets_stay_staged_through_substeps_and_refresh_after_reset(self):
        asset = SimpleNamespace(position=torch.zeros(1, 3), writes=0)
        env = SimpleNamespace(
            asset=asset, cfg=SimpleNamespace(), reference=torch.tensor([[1., 9., 3.]]), root_updates=0,
        )
        cfg = SimpleNamespace(residual_joint_name_expr=[], use_reference_residual=True, residual_alpha=.5)
        term = namespace[action.name](cfg, env)

        term.process_actions(torch.tensor([[2., 4.]]))
        for _ in range(4):
            term.apply_actions()
        self.assertEqual(asset.position.tolist(), [[2., 9., 5.]])
        self.assertEqual(asset.writes, 2)
        self.assertEqual(env.root_updates, 4)

        env.reference[0, 1] = 10.
        term.process_actions(torch.tensor([[4., 2.]]))
        term.apply_actions()
        self.assertEqual(asset.position.tolist(), [[3., 10., 4.]])
        self.assertEqual(asset.writes, 4)

        term.reset(torch.tensor([0]))
        env.reference[0, 1] = 11.
        term.apply_actions()
        self.assertEqual(asset.position.tolist(), [[3., 11., 4.]])
        self.assertEqual(asset.writes, 6)
