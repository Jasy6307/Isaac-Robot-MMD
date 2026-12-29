import copy
import unittest
from types import SimpleNamespace
import torch
from source.train_workflow.utils.full_course import FullPractice, next_full_check
from source.train_workflow.utils.independent_validation import compatible


class FullCourseTests(unittest.TestCase):
    def test_environment_roles_and_end_hold(self):
        sampler = FullPractice(90., .05, "cpu")
        trial = dict(acceptance=dict(failures=[dict(time_s=43.2)]))
        sampler.refresh([dict(kind="full", iteration=749, results=[trial])], False)
        ids = torch.arange(2000)
        starts, lengths = sampler.sample(ids, 1840)
        full = ids % 20 < 15
        self.assertEqual(int(full.sum()), 1500)
        self.assertTrue((starts[full] == 0).all() and (lengths[full] == 1840).all())
        self.assertTrue(((lengths[~full]>=160) & (lengths[~full]<=300)).all())
        self.assertTrue(((starts+lengths)[~full] <= 1800).all())
        self.assertTrue((starts[ids % 20 == 15] == 804).all())
        nearby = starts[ids % 20 == 18]
        self.assertTrue(((nearby>=764) & (nearby<=824)).all())
        self.assertTrue((sampler.sample(ids[full], 1840)[1]==1840).all())
        sampler.refresh([], True)
        starts, lengths = sampler.sample(ids, 1840)
        self.assertTrue((starts == 0).all() and (lengths == 1840).all())

    def test_recent_evidence_only(self):
        sampler = FullPractice(90., .05, "cpu")
        sampler.refresh([dict(kind="full", iteration=i, results=[dict(quality=dict(first_issue_s=i))])
                         for i in range(4)] + [dict(kind="coverage")], False)
        self.assertEqual(sorted(sampler.targets.tolist()), [1,2,2,3,3,3,3])

    def test_resume_after_pass(self):
        state = SimpleNamespace(last_iteration=1750, streak=1, interval=750)
        self.assertEqual(next_full_check(1875,1000,state,250),2000)
        state.last_iteration, state.streak = 2000, 0
        self.assertEqual(next_full_check(2125,1000,state,250),2750)

    def test_comparison_requires_the_same_verdict_and_close_metrics(self):
        metrics = dict(leg_p95=.15,height_p95=.05,tilt_p95=.1,swing_error_p95_m=.03,swing_early_contact_s=.1)
        trial = dict(reached_s=90., acceptance=dict(metrics=metrics, failures=[]))
        original = [dict(seed=i,completed=1,quality_passed=True,acceptance_passed=True,results=[trial])
                    for i in range(3)]
        small = copy.deepcopy(original)
        self.assertTrue(compatible(original, small))
        self.assertFalse(compatible(original, small[:-1]))
        small[1]["acceptance_passed"] = False
        self.assertFalse(compatible(original, small))
        small[1]["acceptance_passed"] = True
        small[0]["results"][0]["acceptance"]["metrics"]["leg_p95"] += .1
        self.assertFalse(compatible(original, small))

    def test_worker_calibration_switch_and_fallback(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import Mock, patch
        from source.train_workflow.utils import independent_validation as iv

        with TemporaryDirectory() as root:
            ctl, runner, wrapped, progress = Mock(), Mock(), Mock(), Mock()
            ctl.device = "cpu"
            ctl.log_dir = Path(root)
            ctl.validation_backend_state = {}
            ctl.report = {"episode_duration_s": 90.}
            wrapped.unwrapped.num_envs = 12288
            args = SimpleNamespace(full_validation_backend="auto", full_validation_envs=256,
                                   auto_validation_record=False)
            def check():
                return iv.validate_full(ctl, runner, wrapped, [42,43,44], args, progress, 750)
            with patch.object(iv.subprocess, "run") as run, patch.object(iv, "read_worker") as read, \
                    patch.object(iv, "compatible", return_value=True) as match, patch.object(iv, "publish_worker") as publish:
                self.assertIs(check(), ctl.validate_seeds.return_value)
                publish.assert_not_called()
                self.assertIs(check(), read.return_value)
                publish.assert_called_once()
                run.side_effect = OSError("worker unavailable")
                self.assertIs(check(), ctl.validate_seeds.return_value)
                run.side_effect = None
                args.full_validation_envs = 512
                match.return_value = False
                self.assertIs(check(), ctl.validate_seeds.return_value)
                self.assertEqual(ctl.validation_backend_state["status"], "mismatch")
                self.assertIs(check(), ctl.validate_seeds.return_value)
                self.assertEqual(run.call_count, 4)
                publish.assert_called_once()

