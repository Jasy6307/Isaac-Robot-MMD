"""Regression checks for contact sign, friction, and flight masking."""
import unittest
from types import SimpleNamespace

import numpy as np

from source.train_workflow.utils.grounding.balance import (
    Repair, correction_envelope, persistent_mask, jump_protection, protected_dynamics_interior,
)
from source.train_workflow.utils.grounding.balance_dynamics import Dynamics, cross_matrix
from source.train_workflow.scripts.balance_replay_guard import decisions


class BalanceTests(unittest.TestCase):
    def test_replay_guard_keeps_tradeoffs_and_checks_recovery(self):
        windows = [dict(start=0,end=6,selected=2),dict(start=6,end=8,selected=0),
                   dict(start=8,end=12,selected=3)]
        base = np.ones((15,3))
        trial = base.copy()
        trial[6:8] += 1
        trial[8:] += [1,-.5,1]
        rows = list(decisions(windows,base,trial))
        self.assertEqual([row["rollback"] for row in rows], [True,False])
        self.assertEqual(rows[0]["evaluated_until"],8)
        with self.assertRaises(ValueError):
            list(decisions(windows[::-1],base,trial))

    def test_contact_moment_sign(self):
        arm = np.array([.12, -.03, -.75])
        force = np.array([.1, -.1, 1.])
        np.testing.assert_allclose(cross_matrix(arm) @ force, np.cross(arm, force))

    def test_pressure_and_friction(self):
        model = Dynamics.__new__(Dynamics)
        model.weight = 1.
        model.friction = .5
        model.limits = np.ones(1)
        state = SimpleNamespace(
            points=np.array([[[.1, 0., 0.], [-.1, 0., 0.]]]),
            active=np.ones((1, 2), bool), miss=np.zeros((1, 2)),
            com=np.array([[0., 0., .75]]), force=np.array([[0., 0., 1.]]),
            moment=np.array([[0., -.06, 0.]]), torque=np.zeros((1, 1)),
            leverage=np.zeros((1, 1, 2, 3)), cop=np.array([[.06, 0.]]))
        load, correction = model.loads(state, return_feedback=True)
        self.assertLess(load.max(), .0001)
        self.assertLess(np.linalg.norm(correction), .0001)
        state.active[0, 0] = False
        self.assertGreater(model.loads(state)[0, 1], .05)
        state.active[:] = True
        state.force[0, 0] = 1.
        self.assertGreater(model.loads(state)[0, 0], .1)
        state.active[:] = False
        state.force[:] = state.moment[:] = 0.
        self.assertEqual(model.loads(state).max(), 0.)

    def test_window_excludes_airborne_frames_and_isolated_spikes(self):
        repair = Repair.__new__(Repair)
        repair.motion = SimpleNamespace(fps=30.)
        repair.stance = np.ones((100, 2), bool)
        repair.flight = np.zeros(100, bool)
        repair.flight[42:51] = True
        repair.stance[repair.flight] = False
        repair.before = SimpleNamespace(miss=np.zeros((100, 2)))
        repair.before.miss[10] = .2
        self.assertEqual(repair.windows(), [])
        repair.before.miss[20:76] = .08
        windows = repair.windows()
        self.assertEqual(len(windows), 2)
        for start, end in windows:
            self.assertFalse(jump_protection(repair.flight,30)[start:end].any())

    def test_takeoff_and_landing_guards_clip_and_merge(self):
        for fps in (30,60):
            flight = np.zeros(3*fps,bool)
            flight[fps:fps+3] = True
            flight[fps+5:fps+7] = True
            expected = np.zeros_like(flight)
            expected[fps-round(.4*fps):fps+7+round(.3*fps)] = True
            np.testing.assert_array_equal(jump_protection(flight,fps),expected)
            flight[0] = flight[-1] = True
            expected[:1+round(.3*fps)] = expected[-1-round(.4*fps):] = True
            np.testing.assert_array_equal(jump_protection(flight,fps),expected)

    def test_dynamics_stencil_excludes_editable_neighbors(self):
        protected = np.zeros(50, bool)
        protected[10:40] = True
        np.testing.assert_array_equal(
            np.flatnonzero(protected_dynamics_interior(protected,30)),np.arange(20,30))

    def test_sustained_duration_is_in_seconds(self):
        for fps in (30, 60):
            n = round(.3 * fps)
            raw = np.r_[np.ones(n-1), 0, np.ones(n)].astype(bool)
            np.testing.assert_array_equal(persistent_mask(raw, fps), np.arange(2*n) >= n)
            self.assertEqual(raw.sum(), 2*n-1)

    def test_geometry_restore_keeps_interpolation_seams(self):
        blocked = np.zeros(25, bool)
        np.testing.assert_array_equal(correction_envelope(blocked, 30), np.ones(25))
        blocked[12] = True
        weight = correction_envelope(blocked, 30)
        np.testing.assert_array_equal(weight[11:14], np.zeros(3))
        np.testing.assert_allclose(weight, weight[::-1])
        np.testing.assert_array_equal(weight[:7], np.ones(7))
        self.assertTrue(np.all(np.diff(weight[13:19]) > 0))

