"""CPU tests for intent evidence and adaptive sampling safeguards."""
import sys
import unittest
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from source.train_workflow.utils.motion.auto_jump import analyze_signals, event_schedules, apply_review
from source.train_workflow.utils.auto_jump_training import AutoJumpController, curriculum_stage, install_checkpoint_metadata
from source.train_workflow.utils.dance_curriculum import AdaptiveCurriculum
from source.train_workflow.utils.difficulty_sampling import ValidationDifficulty, sampling_bounds
from source.train_workflow.utils.phase_gate import jump_teacher_gate
from source.train_workflow.utils.quality_selection import DEFAULT_LIMITS
from source.train_workflow.utils.short_clip_practice import ShortClipPractice


class ValidationDifficultyTests(unittest.TestCase):
    profile = {"limits": DEFAULT_LIMITS}

    @staticmethod
    def record(seed, iteration, *windows):
        return dict(kind="full", stage="full", seed=seed, iteration=iteration,
                    results=[dict(acceptance=dict(windows=windows))])

    @staticmethod
    def window(start, **metrics):
        return dict(start_s=start, end_s=start + 1., samples=30, **metrics)

    def test_repeatable_component_errors_get_different_normalized_weights(self):
        sampler = ValidationDifficulty(100)
        records = [self.record(seed, 999,
                               self.window(12., support_speed_window=1.6),
                               self.window(40.5, swing_error_window_m=.30),
                               self.window(60., swing_error_window_m=.30 if seed == 42 else 0.))
                   for seed in (42, 43, 44)]
        sampler.update(records, self.profile, 30.)
        uniform = np.full(100, .01)
        probabilities = sampler.probabilities(uniform)
        np.testing.assert_allclose(probabilities[40:42], [.05, .05])
        self.assertGreater(probabilities[12], .01)
        self.assertLess(probabilities[12], probabilities[40])
        self.assertLess(probabilities[60], .01)
        self.assertAlmostEqual(probabilities.sum(), 1.)

        resolved = [self.record(seed, 1999, self.window(40.5, swing_error_window_m=.015))
                    for seed in (42, 43, 44)]
        sampler.update(resolved, self.profile, 30.)
        updated = sampler.probabilities(uniform)
        self.assertLess(updated[40], .05)
        self.assertGreater(updated[12], .01)

    def test_large_priority_set_preserves_coverage(self):
        sampler = ValidationDifficulty(100)
        sampler.ratios[:, 0] = np.linspace(8., 4., 100)
        probabilities = sampler.probabilities(np.full(100, .01))
        self.assertAlmostEqual(probabilities.sum(), 1.)
        self.assertAlmostEqual(probabilities[0], .05)
        self.assertLessEqual(probabilities.max(), .05 + 1.e-12)
        self.assertGreaterEqual(probabilities.min(), .004 - 1.e-12)

    def test_legacy_direct_overspeed_does_not_change_the_restored_baseline(self):
        sampler = ValidationDifficulty(100)
        uniform = np.full(100, .01)
        records = [
            dict(self.record(42, 999, self.window(12., support_overspeed_fraction=.20),
                             self.window(45., swing_error_window_m=.20)), kind="coverage", stage="short"),
            dict(self.record(42, 999, self.window(12., support_overspeed_fraction=.16)),
                 kind="coverage", stage="short"),
        ]
        sampler.update(records, self.profile, 30.)
        np.testing.assert_array_equal(sampler.probabilities(uniform), uniform)
        sampler.ratios[20, 1] = 2.
        expected = sampler.probabilities(uniform)
        saved = sampler.state_dict()
        saved["components"]["short_support_overspeed"] = [10.] * 100
        restored = ValidationDifficulty(100)
        restored.restore(saved, [], "short", self.profile, 30.)
        np.testing.assert_array_equal(restored.probabilities(uniform), expected)

    def test_old_checkpoint_bootstraps_from_latest_full_seeds_and_restores(self):
        sampler = ValidationDifficulty(100)
        history = [self.record(seed, 999, self.window(5., swing_error_window_m=.45))
                   for seed in (42, 43, 44)]
        history += [self.record(seed, 1999, self.window(22., swing_error_window_m=.30))
                    for seed in (42, 43, 44)]
        history.append(dict(self.record(42, 1999, self.window(60., swing_error_window_m=.45)), kind="coverage"))
        sampler.restore(None, history, "full", self.profile, 30.)
        self.assertEqual(sampler.iteration, 2000)
        expected = sampler.probabilities(np.full(100, .01))
        self.assertAlmostEqual(expected[22], .05)
        self.assertLess(expected[5], .01)
        self.assertLess(expected[60], .01)
        restored = ValidationDifficulty(100)
        restored.restore(sampler.state_dict(), [], "full", self.profile, 30.)
        np.testing.assert_array_equal(restored.probabilities(np.full(100, .01)), expected)


class ShortClipPracticeTests(unittest.TestCase):
    profile = {"limits": DEFAULT_LIMITS}
    uniform = np.full(90, 1. / 90.)

    @staticmethod
    def trial(start, *, elapsed=5., windows=(), failures=(), reset=None):
        return dict(start_s=start, reached_s=start + elapsed, completed=elapsed == 5.,
                    acceptance=dict(windows=windows, failures=failures, reset_metrics=reset or {}))

    @classmethod
    def record(cls, iteration, *trials):
        regular = [cls.trial(float(i)) for i in range(20)]
        trials = {trial["start_s"]: trial for trial in (*regular, *trials)}.values()
        return dict(iteration=iteration - 1, seed=42, episode_seconds=5., tested=len(trials),
                    completed=sum(trial["completed"] for trial in trials), results=list(trials))

    @classmethod
    def swing_trials(cls, error=.09):
        window = ValidationDifficultyTests.window(66.5, swing_error_window_m=error)
        failures = [dict(check="swing_error_window_m", time_s=66.5)] if error > .06 else []
        return [cls.trial(start, windows=[window], failures=failures) for start in (63., 64.)]

    def test_uses_old_distribution_until_two_stable_checks_then_samples_the_approach(self):
        practice = ShortClipPractice(90., 30.)
        trials = self.swing_trials()
        unfinished = [self.trial(float(i), elapsed=1.) for i in range(3)]
        practice.update(self.record(200, *trials, *unfinished), self.profile, 200)
        self.assertEqual(practice.completion_streak, 0)
        practice.update(self.record(400, *trials, *unfinished[:2]), self.profile, 200)
        self.assertEqual(practice.completion_streak, 1)
        self.assertIsNone(practice.plan(self.uniform))
        record = self.record(600, *trials, *unfinished[:2])
        practice.update(record, self.profile, 200)
        plan = practice.plan(self.uniform)
        np.testing.assert_array_equal(plan.starts_s, [63., 64., 65.])
        self.assertEqual(record["short_clip_practice"]["repeated_windows"], 1)
        self.assertAlmostEqual(plan.issue_shares["swing_height"], .03)
        self.assertAlmostEqual(plan.practice_weights.sum(), .03)

    def test_isolated_reset_targets_the_exact_start_and_one_late_fall_does_not(self):
        practice = ShortClipPractice(90., 30.)
        trials = (self.trial(13.27, elapsed=.2), self.trial(55., elapsed=2.),
                  self.trial(72.4, reset={"swing_error_window_m": .10},
                             failures=[dict(check="swing_error_window_m", time_s=72.0)]))
        for iteration in (200, 400):
            practice.update(self.record(iteration, *trials), self.profile, 200)
        plan = practice.plan(self.uniform)
        np.testing.assert_allclose(plan.starts_s, [398 / 30., 72.4])
        self.assertEqual(set(practice.priorities), {("reset", "incomplete", 398), ("reset", "swing_height", 2172)})

    def test_motion_consensus_does_not_also_label_that_window_as_reset_specific(self):
        practice = ShortClipPractice(90., 30.)
        nearby_reset = self.trial(66.4, reset={"swing_error_window_m": .10},
                                  failures=[dict(check="swing_error_window_m", time_s=66.5)])
        for iteration in (200, 400):
            practice.update(self.record(iteration, *self.swing_trials(), nearby_reset), self.profile, 200)
        self.assertEqual(set(practice.priorities), {("window", "swing_height", 133)})

    def test_support_uses_actual_gate_failures_and_has_a_separate_budget(self):
        practice = ShortClipPractice(90., 30.)
        windows = [ValidationDifficultyTests.window(40.5, support_speed_window=.50, support_overspeed_fraction=.20)]

        def trial_at(start, failed):
            checks = [dict(check="support_speed_p95", time_s=None)] if failed else []
            return self.trial(start, windows=windows, failures=checks)

        for iteration in (200, 400):
            practice.update(self.record(iteration, trial_at(37., False), trial_at(38., False)), self.profile, 200)
        self.assertIsNone(practice.plan(self.uniform))
        for iteration in (600, 800):
            practice.update(self.record(iteration, trial_at(37., True), trial_at(38., True), *self.swing_trials()),
                            self.profile, 200)
        mixed = practice.plan(self.uniform)
        self.assertAlmostEqual(mixed.issue_shares["support_overspeed"], .04)
        self.assertAlmostEqual(mixed.issue_shares["swing_height"], .03)
        floor, cap = sampling_bounds(len(self.uniform))
        base = np.full(90, (1. - cap - floor) / 88)
        base[0], base[65] = floor, cap
        plan = practice.plan(base)
        self.assertGreaterEqual(plan.bucket_probabilities.min(), floor - 1.e-12)
        self.assertLessEqual(plan.bucket_probabilities.max(), cap + 1.e-12)
        self.assertAlmostEqual(plan.bucket_probabilities.sum(), 1.)
        self.assertTrue(np.all(plan.baseline_weights >= .9 * base - 1.e-12))
        self.assertLessEqual(plan.practice_weights.sum(), .10)

    def test_recovery_requires_observations_and_survives_resume(self):
        practice = ShortClipPractice(90., 30.)
        failed = self.swing_trials()
        for iteration in (200, 600, 600):
            practice.update(self.record(iteration, *failed), self.profile, 200)
        self.assertIsNone(practice.plan(self.uniform))
        state = json.loads(json.dumps(practice.state_dict()))
        practice = ShortClipPractice(90., 30.)
        practice.restore(state)
        practice.update(self.record(800, *failed), self.profile, 200)
        full = practice.plan(self.uniform).practice_weights.sum()
        unknown = self.record(1000, self.trial(63.), self.trial(64.))
        practice.update(unknown, self.profile, 200)
        self.assertAlmostEqual(practice.plan(self.uniform).practice_weights.sum(), full)
        clean = self.swing_trials(error=.02)
        practice.update(self.record(1200, *clean), self.profile, 200)
        self.assertAlmostEqual(practice.plan(self.uniform).practice_weights.sum(), full)
        practice.update(self.record(1400, *clean), self.profile, 200)
        self.assertAlmostEqual(practice.plan(self.uniform).practice_weights.sum(), .5 * full)
        for iteration in (1600, 1800, 2000):
            practice.update(self.record(iteration, *clean), self.profile, 200)
        self.assertIsNone(practice.plan(self.uniform))


class AutoJumpTests(unittest.TestCase):
    def signals(self):
        fps = 60
        t = np.arange(240) / fps
        pulse = np.maximum(0., 1 - ((t - 2) / .22) ** 2) * .12
        feet = np.zeros((len(t), 2, 3))
        feet[:, :, 2] = pulse[:, None]
        feet[:, 0, 1], feet[:, 1, 1] = .2, -.2
        return pulse, feet, fps

    def test_stationary_has_no_events(self):
        z, feet, fps = self.signals()
        self.assertEqual(analyze_signals(z * 0, feet * 0, fps)["events"], [])

    def test_root_bobbing_with_grounded_feet_is_not_jump(self):
        z, feet, fps = self.signals()
        feet[:, :, 2] = 0
        self.assertEqual(analyze_signals(z, feet, fps)["events"], [])

    def test_one_foot_lift_is_not_bilateral_flight(self):
        z, feet, fps = self.signals()
        feet[:, 0, 2] = 0
        self.assertEqual(analyze_signals(z, feet, fps)["events"], [])

    def test_swing_intent_requires_height_gap_and_grounded_lower_foot(self):
        feet = np.zeros((90, 2, 3))
        feet[:, 1, 2] = .2
        report = analyze_signals(np.zeros(90), feet, 30.)
        self.assertTrue(np.asarray(report["swing_feet"])[:, 1].all())
        self.assertFalse(np.asarray(report["swing_feet"])[:, 0].any())
        np.testing.assert_allclose(np.asarray(report["swing_gap_m"])[:, 1], .2)
        invalid = analyze_signals(np.zeros(90), feet, 30., np.zeros(90, bool))
        self.assertFalse(np.asarray(invalid["swing_feet"]).any())
        # Even with a height difference, two feet rising together are not
        # positive evidence that the lower foot should stay on the ground.
        feet[30:, :, 2] += .15
        airborne = analyze_signals(np.zeros(90), feet, 30.)
        self.assertFalse(np.asarray(airborne["swing_feet"])[35:45].any())

    def test_bilateral_reference_jump_and_time_shift(self):
        z, feet, fps = self.signals()
        report = analyze_signals(z, feet, fps)
        self.assertEqual(len(event_schedules(report)), 1)
        shifted = analyze_signals(np.r_[np.zeros(60), z],
                                 np.concatenate((np.repeat(feet[:1], 60, axis=0), feet)), fps)
        a, b = event_schedules(report)[0][2][0], event_schedules(shifted)[0][2][0]
        self.assertAlmostEqual(b - a, 1.)

    def test_uncertain_intent_cannot_enable_flight_reward(self):
        z, feet, fps = self.signals()
        report = analyze_signals(z, feet, fps, np.zeros(len(z), bool))
        self.assertEqual(event_schedules(report), ())

    def test_small_bilateral_bob_is_candidate_not_mandatory_flight(self):
        z, feet, fps = self.signals()
        z *= .5
        feet[:, :, 2] *= .5
        report = analyze_signals(z, feet, fps)
        self.assertTrue(report["events"])
        self.assertEqual(event_schedules(report), ())
        peak = int(np.argmax(z))
        self.assertFalse(any(report["support_feet"][peak]))

    def test_large_slower_reference_flight_is_not_rejected_only_for_speed(self):
        _, feet, fps = self.signals()
        t = np.arange(len(feet)) / fps
        z = np.clip((t - 1.4) * .375, 0., .15)
        z[t > 2.2] = np.maximum(0., .15 - (t[t > 2.2] - 2.2) * .375)
        report = analyze_signals(z, feet, fps)
        self.assertTrue(event_schedules(report))
        self.assertLess(report["events"][0]["evidence"]["upward_mps"], .45)

    def test_support_reward_pays_for_contact_without_rewarding_unknown_or_flight(self):
        root = Path(__file__).resolve().parents[3]
        tree = ast.parse((root / "source/my_task/mdp/auto_jump.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "support_reward")
        metrics = dict(required=torch.tensor([True,True,False]), expected=torch.zeros((3,2), dtype=torch.bool),
                       contacts=torch.tensor([[False,False],[True,False],[False,False]]))
        ns = dict(torch=torch, _support_details=lambda *args: (metrics, torch.zeros(3)))
        exec(compile(ast.Module(body=[node], type_ignores=[]), "positive_support_test", "exec"), ns)
        self.assertEqual(ns["support_reward"](None, None, None).tolist(), [0.,1.,0.])

    def test_support_review_is_reference_bound_and_removes_flight_request(self):
        z, feet, fps = self.signals()
        report = analyze_signals(z, feet, fps)
        report["source_sha256"] = "test"
        review = dict(source_sha256="wrong", support_windows=[])
        with self.assertRaises(ValueError):
            apply_review(report, review)
        review = dict(source_sha256="test", support_windows=[dict(start_s=1.5, end_s=2.5, reason="review")])
        apply_review(report, review)
        self.assertEqual(event_schedules(report), ())
        self.assertEqual(report["events"][0]["confidence"], "reviewed_support")

    def test_repair_sampler_rehearses_support_flight_and_full_motion(self):
        c = self.controller()
        c.env.episode_length_buf = torch.zeros(2000, dtype=torch.long)
        c.env.termination_manager = SimpleNamespace(terminated=torch.zeros(2000, dtype=torch.bool))
        c.report.update(repair_training=True, support_windows=[dict(start_s=27., end_s=28.)],
                        events=[dict(flight_reward=True, phases=[[16.,16.2],[16.2,16.4],[16.4,16.7],[16.7,17.]])])
        starts, targets = c.reset(torch.arange(2000), torch.zeros(2000, dtype=torch.long))
        self.assertTrue(bool((targets == 3000).any()))
        self.assertTrue(bool((starts == 792).any()))
        self.assertTrue(bool((starts == 462).any()))

    def support_case(self, report, protected=False):
        root = Path(__file__).resolve().parents[3]
        tree = ast.parse((root / "source/my_task/mdp/auto_jump.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "support_metrics")
        contacts = torch.tensor([[False,False],[True,False],[False,True],[True,True]])
        phase = torch.zeros((4,4), dtype=torch.bool)
        phase[0,2] = protected
        ns = dict(torch=torch, motion_steps=lambda env: torch.zeros(4),
                  jump=SimpleNamespace(phases=lambda env: phase, full_step_ground_contacts=lambda env: contacts))
        exec(compile(ast.Module(body=[node], type_ignores=[]), "support_test", "exec"), ns)
        env = SimpleNamespace(num_envs=4, device="cpu", step_dt=1., cfg=SimpleNamespace(auto_jump_report=report))
        return ns["support_metrics"](env)

    def test_reviewed_support_allows_single_foot_support(self):
        metrics = self.support_case(dict(support_windows=[dict(start_s=0.,end_s=1.)]))
        self.assertEqual(metrics["unexpected_air"].tolist(), [True,False,False,False])
        self.assertFalse(bool(metrics["missing_feet"].any()))

    def test_unknown_regions_are_not_hard_ground_constraints(self):
        metrics = self.support_case({})
        self.assertFalse(bool(metrics["required"].any()))
        self.assertFalse(bool(metrics["unexpected_air"].any()))

    def test_true_flight_is_protected_and_known_foot_ownership_respected(self):
        metrics = self.support_case(dict(fps=30., support_feet=[[1,0]]), protected=True)
        self.assertFalse(metrics["required"][0])
        self.assertEqual(metrics["missing_feet"][:,0].tolist(), [False,False,True,False])
        self.assertFalse(bool(metrics["missing_feet"][:,1].any()))

    def test_invalid_input_fails(self):
        z, feet, fps = self.signals()
        for bad in (0, float("nan")):
            with self.assertRaises(ValueError):
                analyze_signals(z, feet, bad)
        feet[10, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            analyze_signals(z, feet, fps)

    def controller(self):
        env = SimpleNamespace(device="cpu", step_dt=1/30.)
        report = dict(duration_s=100., source_sha256="test", events=[])
        # Existing test output root; no simulator, no policy or data writes.
        return AutoJumpController(env, report, Path(__file__).resolve().parents[3] / "output/auto-jump/tests")

    def test_full_sampler_includes_end_hold_and_old_state_can_resume(self):
        c = self.controller()
        old = c.state_dict()
        self.assertEqual(old.pop("workflow_version"), "V5")
        old.pop("end_hold_seconds")
        c.report["end_hold_seconds"] = 2.
        c.load_state_dict(old)
        c.stage = "full"
        c.env.episode_length_buf = torch.zeros(4, dtype=torch.long)
        c.env.termination_manager = SimpleNamespace(terminated=torch.zeros(4, dtype=torch.bool))
        starts, targets = c.reset(torch.arange(4), torch.zeros(4, dtype=torch.long))
        self.assertEqual(starts.tolist(), [0]*4)
        self.assertEqual(targets.tolist(), [3060]*4)
        self.assertEqual(c.state_dict()["end_hold_seconds"], 2.)

    def test_sampler_preserves_uniform_coverage(self):
        c = self.controller()
        c.prior[20] = 3
        c.difficulty[20] = 4
        p = c.probabilities()
        self.assertAlmostEqual(float(p.sum()), 1., places=6)
        self.assertTrue(bool((p >= .4 / c.bins).all()))
        self.assertGreater(p[20], p[0])

    def test_full_stage_restarts_every_environment_from_the_first_frame(self):
        from unittest.mock import patch

        c = self.controller()
        c.configure(.85)
        c.env.episode_length_buf = torch.tensor([0, 90, 360, 2100])
        c.env.termination_manager = SimpleNamespace(terminated=torch.tensor([False, True, True, False]))
        with patch("torch.multinomial", side_effect=AssertionError("Full-stage resets must not sample clips")), \
                patch("torch.rand", side_effect=AssertionError("Full-stage resets must not sample a start")):
            starts, targets = c.reset(torch.arange(4), c.env.episode_length_buf)
        self.assertEqual(starts.tolist(), [0] * 4)
        self.assertEqual(targets.tolist(), [3000] * 4)
        self.assertEqual(c.failures[3].item(), 1.)
        self.assertEqual(c.failures[12].item(), 1.)

    def test_short_practice_reset_samples_exact_starts_with_old_jitter_for_other_draws(self):
        from unittest.mock import patch

        env = SimpleNamespace(device="cpu", step_dt=1/30., episode_length_buf=torch.zeros(2, dtype=torch.long),
                              termination_manager=SimpleNamespace(terminated=torch.zeros(2, dtype=torch.bool)))
        report = dict(duration_s=90., source_sha256="practice", events=[], curriculum_mode="adaptive", control_hz=30.)
        c = AutoJumpController(env, report, Path(__file__).resolve().parents[3] / "output/auto-jump/tests")
        c.adaptive_curriculum = AdaptiveCurriculum(0., 200, duration_s=90.)
        c.quality_profile = ShortClipPracticeTests.profile
        baseline = c.probabilities().clone()
        for iteration in (200, 400):
            record = ShortClipPracticeTests.record(iteration, *ShortClipPracticeTests.swing_trials())
            c.update_short_clip_practice(record, 200)
        with patch("torch.multinomial", return_value=torch.tensor([20, c.bins])) as choose, \
                patch("torch.rand", return_value=torch.full((2,), .5)):
            starts, targets = c.reset(torch.arange(2), torch.zeros(2, dtype=torch.long))
        self.assertEqual(starts.tolist(), [582, 1890])
        self.assertEqual(targets.tolist(), [150, 150])
        self.assertEqual(len(choose.call_args.args[0]), c.bins + 3)
        c.adaptive_curriculum.stage = "long"
        c.configure(.55)
        torch.testing.assert_close(c.probabilities(), baseline)
        self.assertIsNone(c._short_practice_draw)

    def test_short_and_long_clips_can_reach_the_end_and_hold(self):
        from unittest.mock import patch
        env = SimpleNamespace(device="cpu", step_dt=1/30., episode_length_buf=torch.zeros(4,dtype=torch.long),
            termination_manager=SimpleNamespace(terminated=torch.zeros(4,dtype=torch.bool)))
        c = AutoJumpController(env, dict(duration_s=15.5,end_hold_seconds=2.,events=[],source_sha256="tail"),
            Path(__file__).resolve().parents[3]/"output/auto-jump/tests")
        for stage, expected_start, expected_target in (("short", 375, 150), ("long", 105, 420)):
            with self.subTest(stage=stage):
                c.stage = stage
                with patch("torch.multinomial", return_value=torch.full((4,), 14)), \
                        patch("torch.rand", return_value=torch.full((4,), .5)):
                    starts, targets = c.reset(torch.arange(4), torch.zeros(4, dtype=torch.long))
                self.assertEqual(starts.tolist(), [expected_start] * 4)
                self.assertEqual(targets.tolist(), [expected_target] * 4)

    def test_adaptive_reset_uses_configured_clip_lengths(self):
        from unittest.mock import patch

        env = SimpleNamespace(device="cpu", step_dt=1/30., episode_length_buf=torch.zeros(4, dtype=torch.long),
                              termination_manager=SimpleNamespace(terminated=torch.zeros(4, dtype=torch.bool)))
        c = AutoJumpController(env, dict(duration_s=197.13, events=[], source_sha256="extended"),
                               Path(__file__).resolve().parents[3]/"output/auto-jump/tests")
        for stage, progress, seconds in (("short", 0., 5), ("long", .55, 20), ("extended", .70, 60)):
            with self.subTest(stage=stage):
                c.adaptive_curriculum = AdaptiveCurriculum(progress, 200, dict(version=1, stage=stage),
                                                           duration_s=c.duration, long_interval=500)
                c.configure(progress)
                with patch("torch.multinomial", return_value=torch.full((4,), 20)), \
                        patch("torch.rand", return_value=torch.full((4,), .5)):
                    _, targets = c.reset(torch.arange(4), torch.zeros(4, dtype=torch.long))
                self.assertEqual(c.stage, stage)
                self.assertEqual(targets.tolist(), [seconds * 30] * 4)

    def test_short_stage_middle_clip_does_not_extend_into_hold(self):
        from unittest.mock import patch
        c = self.controller()
        c.report["end_hold_seconds"] = 2.
        c.env.episode_length_buf=torch.zeros(4,dtype=torch.long)
        c.env.termination_manager=SimpleNamespace(terminated=torch.zeros(4,dtype=torch.bool))
        with patch("torch.multinomial",return_value=torch.full((4,),20)), \
                patch("torch.rand", return_value=torch.full((4,), .5)):
            starts, targets = c.reset(torch.arange(4),torch.zeros(4,dtype=torch.long))
        self.assertTrue(bool((starts>0).all()))
        self.assertEqual(targets.tolist(),[90]*4)

    def test_unvisited_bins_are_not_marked_successful(self):
        c = self.controller()
        c.sums[10], c.counts[10] = 0., 10.
        c.update()
        self.assertLess(c.difficulty[10], 1.)
        self.assertEqual(c.difficulty[90], 1.)

    def test_difficulty_increases_and_then_recovers(self):
        c = self.controller()
        c.sums[10], c.counts[10], c.failures[10] = 30., 10., 2.
        c.update()
        high = c.difficulty[10].item()
        self.assertGreater(high, 1.)
        c.sums[10], c.counts[10] = 0., 10.
        c.update()
        self.assertLess(c.difficulty[10], high)

    def test_failure_is_assigned_to_original_reference_time(self):
        c = self.controller()
        c.env.episode_length_buf = torch.tensor([30])
        c.env.termination_manager = SimpleNamespace(terminated=torch.tensor([True]), time_outs=torch.tensor([False]))
        c.reset(torch.tensor([0]), torch.tensor([630]))
        self.assertEqual(c.failures[21], 1.)
        self.assertEqual(c.failures[1], 0.)

    def test_probe_keeps_first_failure_and_original_time(self):
        c = self.controller()
        c.env.episode_length_buf = torch.tensor([30])
        c.env.termination_manager = SimpleNamespace(terminated=torch.tensor([True]), time_outs=torch.tensor([False]))
        c.probe = dict(active=torch.tensor([True]), completed=torch.tensor([False]),
                       steps=torch.tensor([0]), failures=torch.zeros(100),
                       starts=torch.tensor([600]), targets=torch.tensor([90]))
        c.reset(torch.tensor([0]), torch.tensor([630]))
        c.reset(torch.tensor([0]), torch.tensor([631]))
        self.assertEqual(c.probe["failures"][21], 1.)
        self.assertEqual(c.probe["steps"][0], 30)
        self.assertFalse(c.probe["completed"][0])

    def test_resume_rejects_wrong_reference(self):
        c = self.controller()
        state = c.state_dict()
        state["source_sha256"] = "different"
        with self.assertRaises(ValueError):
            c.load_state_dict(state)

    def test_curriculum_boundaries(self):
        self.assertEqual([curriculum_stage(x) for x in (0., .55, .85, 1.)],
                         ["short", "long", "full", "full"])

    def test_teacher_gate_is_bounded_smooth_and_absent_from_normal_segments(self):
        schedules = (((2.,2.1),(2.1,2.2),(2.2,2.4),(2.4,2.6)),)
        times = torch.tensor([0.,1.4,1.55,1.7,2.3,3.05,3.2,5.])
        gate = jump_teacher_gate(times,schedules)
        torch.testing.assert_close(gate,torch.tensor([0.,0.,.5,1.,1.,.5,0.,0.]),atol=1e-5,rtol=1e-5)
        self.assertFalse(bool(jump_teacher_gate(times,()).any()))

    def test_intermediate_checkpoints_preserve_curriculum_and_progress(self):
        saved = []
        runner = SimpleNamespace(current_learning_iteration=39,
                                 save=lambda path, infos: saved.append(infos))
        c = self.controller()
        c.counts[10] = 5
        install_checkpoint_metadata(runner, c, start=20, total=100, initial_progress=.5)
        runner.save("test.pt")
        self.assertAlmostEqual(saved[-1]["auto_curriculum"]["progress"], .6)
        self.assertEqual(saved[-1]["auto_curriculum"]["source_sha256"], "test")
        self.assertEqual(saved[-1]["auto_curriculum"]["observed_steps"][10], 5)
        explicit = {"auto_curriculum": {"progress": .7}}
        runner.save("test.pt", infos=explicit)
        self.assertEqual(saved[-1], explicit)

    def test_resume_rejects_different_window_or_frequency(self):
        c = self.controller()
        for key, value in (("duration_s", 99.), ("control_hz", 120.)):
            state = c.state_dict()
            state[key] = value
            with self.assertRaises(ValueError):
                c.load_state_dict(state)

    def test_vectorized_phases_preserve_boundaries_and_empty_schedule(self):
        root = Path(__file__).resolve().parents[3]
        tree = ast.parse((root / "source/my_task/mdp/jump.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "phases")
        ns = dict(torch=torch, motion_steps=lambda env: env.steps, PHASES=())
        exec(compile(ast.Module(body=[node], type_ignores=[]), "phase_test", "exec"), ns)
        schedules = (((1., 2.), (2., 3.), (3., 4.), (4., 5.)),
                     ((2., 3.), (3., 4.), (4., 5.), (5., 6.)))
        steps = torch.tensor([0., 1., 2., 2.99, 3., 4., 5., 6.])
        env = SimpleNamespace(steps=steps, step_dt=1., cfg=SimpleNamespace(jump_phase_schedules=schedules))
        actual = ns["phases"](env)
        expected = torch.tensor([[any(s[i][0] <= t < s[i][1] for s in schedules)
                                  for i in range(4)] for t in steps])
        self.assertTrue(torch.equal(actual, expected))
        env.cfg.jump_phase_schedules = ()
        self.assertFalse(bool(ns["phases"](env).any()))


if __name__ == "__main__":
    unittest.main()
