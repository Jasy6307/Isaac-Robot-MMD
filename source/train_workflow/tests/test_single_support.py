"""Automatic, mirrored dance support correction and force evidence."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from source.train_workflow.scripts import compare_dance_auto
from source.train_workflow.tests.test_grounding_core import fixture
from source.train_workflow.utils.grounding import balance, arms, smoothing, dance_optimize
from source.train_workflow.utils.grounding.motion import read_motion, write_motion, sha256
from source.train_workflow.utils.grounding.single_support import profiles, support_windows, improves
from source.train_workflow.utils.grounding.support_replay import contact_metrics, no_regression, read_forces


class SupportTests(unittest.TestCase):
    def test_sides_and_jump_guards(self):
        for fps in (30, 60):
            desired = np.zeros((fps*4, 2))
            desired[:fps, 0] = .03
            desired[fps:2*fps, 1] = .04
            desired[2*fps:3*fps] = .1
            desired[3*fps:, 0] = .04
            self.assertEqual(support_windows(desired, fps), [
                (0, fps, 1), (fps, 2*fps-round(fps*.4), 0),
                (3*fps+round(fps*.3), 4*fps, 1)])
            desired[:] = .02
            desired[:8, 1] = 0
            self.assertFalse(support_windows(desired, fps))

    def test_mirrored_smooth_envelopes(self):
        for left, right in zip(profiles(43, 0), profiles(43, 1), strict=True):
            np.testing.assert_allclose(left, right*[-1,-1,1])
            np.testing.assert_array_equal(right[[0,-1]], 0)
            self.assertLessEqual(np.max(abs(right)), np.deg2rad(3.5))

    def test_offline_gate(self):
        old = dict(swing_assist_bw=.3, support_deficit_bw=.05, wrench_mse=.07, peak_motor_ratio=.9)
        good = dict(old, swing_assist_bw=.25)
        self.assertTrue(improves(old, good))
        self.assertFalse(improves(old, old))
        for k in old:
            self.assertFalse(improves(old, {**good, k:1.1}))

    def test_contact_tradeoffs(self):
        a = np.array([[0., 250], [12, 260], [0, 0]])
        old = contact_metrics(a, 1, 350)
        self.assertEqual(old, contact_metrics(a[:,::-1], 0, 350))
        self.assertEqual(old['both_off'], 1)
        self.assertFalse(no_regression(old, contact_metrics([[0,0],[0,0],[0,250]],1,350)))
        self.assertFalse(no_regression(old, contact_metrics([[0,60],[0,60],[0,60]],1,350)))
        self.assertTrue(no_regression(old, contact_metrics([[0,200]]*3,1,350)))
        with self.assertRaises(ValueError):
            contact_metrics([[0,np.nan]],1,350)

    def test_force_metadata_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'episode_0000'
            p.mkdir()
            motion = SimpleNamespace(path=p/'a.h5', fps=30, delta=np.zeros((30,1)))
            meta = dict(reference=str(motion.path), checkpoint=str(p/'model'), seed=42,
                        play_mode=True, control_hz=30, physics_dt=1/120, contact_source='ground-only',
                        reference_variant='original', end_reason='complete')
            (p/'metadata.json').write_text(json.dumps(meta))
            values = np.zeros((360,3))
            values[:,0] = np.arange(1,361)/120
            def save(data):
                np.savez(p/'samples.npz', columns=['time_s','left_contact_N','right_contact_N'], values=data)
            save(values)
            self.assertEqual(read_forces(p.parent,motion,p/'model',42).shape,(360,2))
            with self.assertRaises(ValueError):
                read_forces(p.parent,motion,p/'model',43)
            save(values[:-1])
            with self.assertRaises(ValueError):
                read_forces(p.parent,motion,p/'model',42)

    def test_auto_default_and_off_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(compare_dance_auto,'execute') as call:
            for mode in ['auto','off','audit','repair']:
                args = ['--vmd',str(Path(tmp)/'test.vmd'),'--output-dir',str(Path(tmp)/mode),'--no-video']
                if mode != 'auto':
                    args.extend(['--balance',mode])
                self.assertEqual(compare_dance_auto.main(args),0)
                self.assertEqual(call.call_args.args[1].balance,mode)

    def test_auto_publishes_only_checked_arrays(self):
        for passed in (True, False):
            with self.subTest(passed=passed), tempfile.TemporaryDirectory() as tmp:
                run = compare_dance_auto.Run(Path(tmp)/'run', False)
                path = run.directory/'arm_stabilized.h5'
                fixture(path)
                run.report('arm_stabilized_validation', dict(sha256=sha256(path)))
                original = read_motion(path)
                (run.directory/'balance').mkdir()
                trial = run.directory/'balance'/'balance_candidate.h5'
                write_motion(original, trial, original.delta+.01)
                candidate = read_motion(trial)
                audit = dict(passed=passed, geometry_passed=True, sha256=sha256(trial))
                with patch.object(balance, 'run_balance', return_value=(None, candidate, dict(after=audit))), \
                     patch.object(dance_optimize,'audit_mesh',return_value=dict(unexpected=[])), \
                     patch.object(dance_optimize,'_hard_checks',return_value=dict(passed=True)), \
                     patch.object(smoothing,'GroundProblem'), patch.object(arms,'ArmRefinement') as arm:
                    arm.return_value.scores.return_value = np.zeros(12)
                    output = compare_dance_auto.balance_prepared(run,path,None,None,None,'cpu',1)
                self.assertEqual(run.data['balance']['applied'],passed)
                np.testing.assert_array_equal(read_motion(output).delta,
                                              candidate.delta if passed else original.delta)
                self.assertEqual(json.loads((run.reports/'arm_stabilized_validation.json').read_text())['sha256'],
                                 sha256(output))
