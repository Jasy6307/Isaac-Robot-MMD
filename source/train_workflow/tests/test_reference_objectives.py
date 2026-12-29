"""Behavior checks for unified rewards: ambiguity, motion shifts and saturation."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from source.train_workflow.utils.reference_objectives import (
    tracking_score, contact_evidence, contact_score, exploration_strength,
    sole_clearance, swing_clearance_cost, swing_clearance_mask, swing_gap_error, swing_gap_cost)
from source.train_workflow.utils.quality_selection import SWING_WINDOW_ERROR_LIMIT_M
from source.train_workflow.utils.auto_jump_training import AutoJumpController
from types import SimpleNamespace


class ReferenceObjectiveTests(unittest.TestCase):
    def test_symmetric_sole_and_relative_height(self):
        target = torch.tensor([[.10, .0]])
        swing = torch.tensor([[True, False]])
        actual = target + torch.tensor([[-.02], [.02]])
        cost = swing_clearance_cost(actual, target, swing, torch.zeros(2, dtype=torch.bool),
                                    shortfall_m=.02, overshoot_m=.02)
        torch.testing.assert_close(cost, torch.tensor([.5, .5]))
        torch.testing.assert_close(swing_gap_error(actual, target, swing), torch.zeros(2), atol=1e-7, rtol=0.)

    def test_signed_ankle_gap_on_both_sides_and_unmarked_frames(self):
        heights = torch.tensor([[.16, .0], [.0, .04], [.1, .0], [.8, .0], [.0, .1]])
        gaps = torch.tensor([[.1, .0], [.0, .1], [.1, .0], [.0, .0], [.1, .0]])
        expected = gaps > 0
        error = swing_gap_error(heights, gaps, expected)
        torch.testing.assert_close(error, torch.tensor([.06, .06, 0., 0., .2]))
        torch.testing.assert_close(swing_gap_error(heights + .5, gaps, expected), error)
        cost = swing_gap_cost(error, SWING_WINDOW_ERROR_LIMIT_M)
        torch.testing.assert_close(cost[:4], torch.tensor([.5, .5, 0., 0.]))
        self.assertTrue(.5 < cost[-1] < 1.)

    def test_clearance_uses_lowest_rotated_sphere_and_ground_plane(self):
        from scipy.spatial.transform import Rotation

        centers = torch.tensor([[[-.05, .025, -.03], [-.05, -.025, -.03],
                                 [.12, .03, -.03], [.12, -.03, -.03]]], dtype=torch.float64).repeat(2, 1, 1)
        radii = torch.full((2, 4), .005, dtype=torch.float64)
        rotations = Rotation.from_euler("xyz", [[.1, .4, .7], [-.25, -.3, .4]])
        quat = torch.tensor(rotations.as_quat())[None]
        z = torch.tensor([[.16, .22]], dtype=torch.float64)
        actual = sole_clearance(z, quat, centers, radii, .025)
        expected = [z[0, i].item() + r.apply(centers[i].numpy())[:, 2].min() - .005 - .025
                    for i, r in enumerate(rotations)]
        np.testing.assert_allclose(actual.numpy()[0], expected, atol=1.e-12)
        torch.testing.assert_close(sole_clearance(z+.4, -quat, centers, radii, .425), actual)

    def test_swing_clearance_exposes_pelvis_drop_with_identical_ankle_gap(self):
        centers = torch.tensor([[[0., 0., -.03]], [[0., 0., -.03]]])
        radii = torch.full((2, 1), .005)
        identity = torch.tensor([0., 0., 0., 1.])
        ankle_z = torch.tensor([[.075, .035]])
        # The reference offsets are pelvis-local. Actual ankle poses include the root displacement.
        ref_centers = centers + torch.tensor([[[0., 0., -.625]], [[0., 0., -.665]]])
        target = sole_clearance(torch.tensor([[.70]]), identity, ref_centers[None], radii, 0.)
        dz = torch.tensor([0., -.01, -.02, -.04, .02, .04])[:, None]
        actual = sole_clearance(ankle_z+dz, identity, centers, radii, 0.)
        torch.testing.assert_close(actual[:, 0]-actual[:, 1], torch.full((6,), .04))
        cost = swing_clearance_cost(actual, target, torch.tensor([[True, False]]),
                                    torch.zeros(6, dtype=torch.bool), shortfall_m=.02, overshoot_m=.04)
        torch.testing.assert_close(cost, torch.tensor([0., .2, .5, .8, .2, .5]))

    def test_clearance_excludes_stance_uncertain_contact_and_protected_jump(self):
        report = dict(frames=6, swing_feet=[[0, 1], [1, 0], [0, 0], [1, 1], [0, 1], [1, 0]],
                      reference_sole_heights_m=[[0., .04], [.01, -.005], [.2, .2],
                                                [.2, .2], [0., .04], [.02, .02]])
        mask = torch.as_tensor(swing_clearance_mask(report))
        self.assertEqual(mask.tolist(), [[False, True], [False, False], [False, False],
                                         [False, False], [False, True], [True, False]])
        target = torch.full((6, 2), .04)
        target[-1, 0] = .010  # Collision target at touchdown, even with a visible-mesh offset.
        actual = torch.zeros_like(target)
        actual[0, 0] = .8  # An error on the opposite foot must not affect this cost.
        actual[0, 1] = .02
        protected = torch.tensor([False, False, False, False, True, False])
        cost = swing_clearance_cost(actual, target, mask, protected, shortfall_m=.02, overshoot_m=.04)
        torch.testing.assert_close(cost, torch.tensor([.5, 0., 0., 0., 0., 0.]))
        report["reference_sole_heights_m"][0][1] = np.nan
        with self.assertRaises(ValueError):
            swing_clearance_mask(report)

    def test_large_tracking_error_still_distinguishes_progress(self):
        error = torch.tensor([0., 1., 25., 100.], requires_grad=True)
        score = tracking_score(error)
        self.assertEqual(score[0], 1.)
        self.assertTrue(bool((score[:-1] > score[1:]).all()))
        score.sum().backward()
        self.assertTrue(bool((error.grad < 0.).all()))

    def test_contacts_reward_both_correct_support_and_correct_release(self):
        contacts = torch.tensor([[1, 0], [1, 1], [0, 0]], dtype=torch.bool)
        support = torch.tensor([[1., 0.]]).expand(3, -1)
        air = torch.tensor([[0., 1.]]).expand(3, -1)
        torch.testing.assert_close(contact_score(contacts, support, air), torch.tensor([1., .5, .5]))
        self.assertEqual(contact_score(contacts, support*0, air*0).sum(), 0.)

    def test_contact_targets_do_not_require_single_foot_or_jump_labels(self):
        feet = np.zeros((120, 2, 3))
        feet[30:60, 1, 2] = .2
        feet[70:90, :, 2] = .2
        support, air = contact_evidence(feet, 30., np.ones(120, bool))
        np.testing.assert_allclose(support[10], [1., 1.])
        np.testing.assert_allclose(support[40], [1., 0.])
        np.testing.assert_allclose(air[40], [0., 1.])
        np.testing.assert_allclose(air[80], [1., 1.])
        self.assertFalse((support*air > 0).any())
        # Translating the reference or adding leading standing frames does
        # not change the intent of this isolated motion segment.
        shifted = feet + np.array([10., -20., 2.])
        s2, a2 = contact_evidence(shifted, 30., np.ones(120, bool))
        np.testing.assert_allclose(support, s2, atol=1.e-12)
        np.testing.assert_allclose(air, a2, atol=1.e-12)
        extended = np.concatenate((np.zeros((60, 2, 3)), feet))
        s3, a3 = contact_evidence(extended, 30., np.ones(180, bool))
        np.testing.assert_allclose(support[5:], s3[65:], atol=1.e-12)
        np.testing.assert_allclose(air[5:], a3[65:], atol=1.e-12)

    def test_ambiguous_and_invalid_contacts_do_not_force_a_label(self):
        feet = np.zeros((90, 2, 3)); feet[:, 1, 2] = .035
        support, air = contact_evidence(feet, 30., np.ones(90, bool))
        np.testing.assert_allclose(support[:, 1], 0., atol=1.e-12)
        np.testing.assert_allclose(air[:, 1], 0., atol=1.e-12)
        support, air = contact_evidence(feet, 30., np.zeros(90, bool))
        self.assertFalse(support.any()); self.assertFalse(air.any())

    def test_jump_aid_retires_instead_of_growing_to_dominate(self):
        self.assertEqual([exploration_strength(x) for x in [0., .25, .5, 1.]], [1., .5, 0., 0.])

    def test_old_sampler_state_cannot_silently_resume_new_reward_contract(self):
        report = dict(duration_s=3., source_sha256="test", events=[], reward_contract={"version": "new"})
        controller = AutoJumpController(SimpleNamespace(device="cpu",step_dt=1/30.), report,
            Path(__file__).resolve().parents[3]/"output/auto-jump/tests")
        state = controller.state_dict(); state.pop("reward_contract")
        with self.assertRaisesRegex(ValueError, "Reward contract changed"):
            controller.load_state_dict(state)


if __name__ == "__main__":
    unittest.main()
