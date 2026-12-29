"""Regression checks for local failures, semantic gates and best-model export."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from source.train_workflow.utils.quality_selection import (
    TRACE_FIELDS,INDEX,generic_profile,assess_trace,calibrate_profile,QualitySelection,resolve_profile,continuous_coverage,
    validate_profile)
from source.train_workflow.utils.auto_jump_training import AutoJumpController,_train_auto_impl,train_auto,first_probe_done
from source.train_workflow.utils.dance_curriculum import (
    DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL,
    DEFAULT_ADAPTIVE_FULL_ACCEPTANCE_INTERVAL,
    DEFAULT_ADAPTIVE_LONG_ACCEPTANCE_INTERVAL,
    REFERENCE_VELOCITY_ACCEPTANCE_SCOPE,
    AdaptiveCurriculum,
    curriculum_stage,
)


def record(passed=True,seed=42,kind="full",score=.5):
    return dict(kind=kind,seed=seed,completed=1,tested=1,quality_passed=True,
                acceptance_passed=passed,acceptance_score=score if passed else None,
                results=[dict(acceptance=dict(windows=[dict(start_s=0.,end_s=1.)]))])


def clip_record(qualified, tested, strict=None, *, reference_velocity=True):
    return dict(kind="coverage", completed=tested, quality_completed=qualified, tested=tested,
                acceptance_completed=qualified if strict is None else strict,
                acceptance_scope=(REFERENCE_VELOCITY_ACCEPTANCE_SCOPE if reference_velocity
                                  else "zero_velocity_reset_diagnostic"))

class GateTests(unittest.TestCase):
    def setUp(self):
        self.report=dict(source_sha256="test",duration_s=3.,control_hz=30.,events=[dict(id=0,flight_reward=True,
            phases=[[.6,.8],[.8,1.],[1.,1.2],[1.2,1.5]],evidence=dict(closing_mps=1.))])
        self.profile=generic_profile(self.report)
        self.trace=np.zeros((90,len(TRACE_FIELDS)))
        t=np.arange(90)/30.;self.trace[:,0]=t
        for key,value in dict(leg=.1,height=.02,tilt=.1,normal=1.,required=1.,contact_left=1.,contact_right=1.,feet_distance=.1).items():
            self.trace[:,INDEX[key]]=value
        event=(t>=.6)&(t<1.5)
        self.trace[event,INDEX["required"]]=0;self.trace[event,INDEX["normal"]]=0
        air=(t>=1.)&(t<1.2)
        self.trace[air,INDEX["contact_left"]]=0;self.trace[air,INDEX["contact_right"]]=0
        self.trace[air & (t>1.),INDEX["qualified"]]=1

    def test_good_jump_and_transition_contacts_pass(self):
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        self.assertTrue(r["passed"],r["failures"])
        self.assertAlmostEqual(r["events"][0]["air_s"],.2)

    def test_all_dances_freeze_the_same_default_contact_tolerance(self):
        for name in ("IRIS_OUT", "ji_le_jing_tu", "another_dance"):
            profile=generic_profile(dict(self.report,source_sha256=name))
            self.assertEqual(profile["swing_limits"],dict(early_contact_s=.4,early_contact_fraction=.9))
            profile["swing_limits"]["early_contact_s"]=.1
        self.assertEqual(generic_profile(self.report)["swing_limits"]["early_contact_s"],.4)

    def test_swing_collapse_fails_even_when_overall_leg_tracking_passes(self):
        self.trace[60:80, INDEX["swing_required"]] = 1
        self.trace[60:80, INDEX["swing_error"]] = .15
        r = assess_trace(self.trace, self.report, self.profile, full=True)
        self.assertIn("swing_height_failure_s", [f["check"] for f in r["failures"]])

    def test_early_swing_contact_has_local_gate_and_transition_tolerance(self):
        self.trace[60:80, INDEX["swing_required"]] = 1
        self.trace[60:63, INDEX["swing_early_contact"]] = 1
        self.assertTrue(assess_trace(self.trace, self.report, self.profile, full=True)["passed"])
        self.trace[60:74, INDEX["swing_early_contact"]] = 1
        r = assess_trace(self.trace, self.report, self.profile, full=True)
        self.assertIn("swing_early_contact_s", [f["check"] for f in r["failures"]])

    def test_repeated_short_touchdowns_cannot_evade_swing_gate(self):
        self.trace[60:90, INDEX["swing_required"]] = 1
        self.trace[60:90, INDEX["swing_early_contact"]] = 1
        self.trace[[69,79], INDEX["swing_early_contact"]] = 0
        r = assess_trace(self.trace, self.report, self.profile, full=True)
        self.assertIn("swing_early_contact_fraction", [f["check"] for f in r["failures"]])

    def test_reference_sole_tolerance_covers_only_near_ground_contact(self):
        report = dict(self.report, fps=30., frames=90, reference_sole_heights_m=[[0., .008]] * 90)
        self.trace[60:90, INDEX["swing_required"]] = 1.
        self.trace[60:90, INDEX["swing_early_contact"]] = 1.
        original = self.trace.copy()
        profile = generic_profile(report)
        result = assess_trace(self.trace, report, profile, full=True)
        self.assertTrue(result["passed"], result["failures"])
        self.assertEqual(result["metrics"]["swing_contact_tolerated_samples"], 30)
        self.assertEqual(result["metrics"]["swing_early_contact_s"], 0.)
        np.testing.assert_array_equal(self.trace, original)

        for sole_row in ([0., .011], [.02, .004], [-.006, .004]):
            with self.subTest(sole_row=sole_row):
                other = dict(report, reference_sole_heights_m=[sole_row] * 90)
                checks = [f["check"] for f in assess_trace(self.trace, other, generic_profile(other), full=True)["failures"]]
                self.assertIn("swing_early_contact_s", checks)
                self.assertIn("swing_early_contact_fraction", checks)

        self.trace[60:80, INDEX["swing_error"]] = .15
        self.trace[31:36, INDEX["contact_left"]] = 1.
        checks = [f["check"] for f in assess_trace(self.trace, report, profile, full=True)["failures"]]
        self.assertIn("swing_height_failure_s", checks)
        self.assertIn("missed_sustained_flight", checks)

    def test_saved_legacy_profile_and_new_sole_geometry_binding(self):
        reference = dict(self.report, fps=30., frames=90)
        legacy = generic_profile(reference)
        report = dict(reference, reference_sole_heights_m=[[.001, .002]] * 90)
        self.assertEqual(validate_profile(report, legacy), legacy)
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(resolve_profile(report, path), legacy)
        profile = resolve_profile(report)
        self.assertEqual(profile["swing_contact_tolerance"]["sole_height_range_m"], [-.005, .010])
        other = dict(report, reference_sole_heights_m=[[.002, .003]] * 90)
        with self.assertRaisesRegex(ValueError, "reference sole geometry"):
            validate_profile(other, profile)

    def test_reference_specific_visual_contact_tolerance_keeps_other_gates(self):
        profile=copy.deepcopy(self.profile)
        strict=copy.deepcopy(self.profile)
        strict["swing_limits"]=dict(early_contact_s=.15,early_contact_fraction=.25)
        self.trace[60:90,INDEX["swing_required"]]=1
        self.trace[60:70,INDEX["swing_early_contact"]]=1
        self.trace[72:78,INDEX["swing_early_contact"]]=1
        self.assertFalse(assess_trace(self.trace,self.report,strict,full=True)["passed"])
        self.assertTrue(assess_trace(self.trace,self.report,profile,full=True)["passed"])
        self.trace[60:90,INDEX["swing_early_contact"]]=1
        self.assertFalse(assess_trace(self.trace,self.report,profile,full=True)["passed"])
        self.trace[:,INDEX["swing_early_contact"]]=0
        self.trace[60:80,INDEX["swing_error"]]=.15
        self.assertFalse(assess_trace(self.trace,self.report,profile,full=True)["passed"])
        self.trace[:,INDEX["swing_error"]]=0
        self.trace[:,INDEX["tilt"]]=.8
        self.assertFalse(assess_trace(self.trace,self.report,profile,full=True)["passed"])

    def test_jump_leg_error_is_not_hidden_by_contact_success(self):
        self.trace[18:45,INDEX["leg"]]=.8
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        self.assertFalse(r["passed"])
        self.assertTrue(any(f["check"]=="jump_leg_p95" for f in r["failures"]))

    def test_tail_only_full_trace_is_assessed_from_tail_start(self):
        trace=self.trace[9:45].copy()
        report=dict(self.report, tail_only=True, tail_start_seconds=.3, episode_duration_s=1.5)
        self.assertTrue(assess_trace(trace,report,generic_profile(report),full=True)["passed"])

    def test_focused_trace_checks_the_original_clock_and_only_local_flight_events(self):
        outside = dict(id=1, flight_reward=True,
                       phases=[[1.8, 1.9], [1.9, 2.], [2., 2.2], [2.2, 2.4]])
        report = dict(self.report, focus_window_s=[.3, 1.5], episode_duration_s=1.2,
                      events=[*self.report["events"], outside])
        profile = generic_profile(report)
        trace = self.trace[9:45].copy()
        result = assess_trace(trace, report, profile, full=True)
        self.assertTrue(result["passed"])
        self.assertEqual([event["id"] for event in result["events"]], [0])
        self.assertFalse(assess_trace(trace[:-2], report, profile, full=True)["passed"])
        trace[21:27, INDEX["contact_left"]] = 1.
        self.assertIn("missed_sustained_flight", [
            failure["check"] for failure in assess_trace(trace, report, profile, full=True)["failures"]])

    def test_end_hold_requires_full_trace_and_checks_tail_quality(self):
        report = dict(self.report, end_hold_seconds=2., episode_duration_s=5.)
        profile = generic_profile(report)
        short = assess_trace(self.trace, report, profile, full=True)
        self.assertIn("incomplete_full_trace", [f["check"] for f in short["failures"]])
        tail = np.repeat(self.trace[-1:], 60, axis=0)
        tail[:,0] = np.arange(90,150)/30.
        extended = np.concatenate((self.trace,tail))
        self.assertTrue(assess_trace(extended,report,profile,full=True)["passed"])
        extended[100:,INDEX["tilt"]] = 1.
        self.assertFalse(assess_trace(extended,report,profile,full=True)["passed"])

    def test_recovered_local_stumble_cannot_hide_in_a_long_easy_motion(self):
        self.trace[60:70,INDEX["height"]]=.5
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        self.assertFalse(r["passed"])
        self.assertTrue(any(f["check"]=="height_window" for f in r["failures"]))

    def test_one_air_frame_is_not_a_jump_and_calibration_cannot_approve_it(self):
        self.trace[31:36,INDEX["contact_left"]]=1
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        self.assertFalse(r["passed"])
        with self.assertRaisesRegex(ValueError,"missing flight"):
            calibrate_profile(self.report,[dict(results=[dict(completed=True,quality=dict(passed=True),acceptance=r)])],[])

    def test_unexpected_air_is_checked_locally_even_when_global_fraction_is_small(self):
        trace=np.tile(self.trace[:1],(900,1));trace[:,0]=np.arange(900)/30.
        trace[600:605,INDEX["unexpected_air"]]=1
        report=dict(self.report,events=[],duration_s=30.)
        r=assess_trace(trace,report,generic_profile(report),full=True)
        self.assertFalse(r["passed"])
        self.assertLess(r["metrics"]["support_air_fraction"],.05)
        self.assertTrue(any(f["check"]=="support_air_s" for f in r["failures"]))

    def test_unknown_intent_does_not_require_support_or_flight(self):
        report=dict(self.report,events=[])
        self.trace[:,INDEX["required"]]=0;self.trace[:,INDEX["contact_left"]]=0;self.trace[:,INDEX["contact_right"]]=0
        self.assertTrue(assess_trace(self.trace,report,generic_profile(report),full=True)["passed"])

    def test_missing_event_only_skips_truncated_coverage_not_full_validation(self):
        trace=self.trace[:15]
        self.assertTrue(assess_trace(trace,self.report,self.profile,full=False)["passed"])
        self.assertFalse(assess_trace(trace,self.report,self.profile,full=True)["passed"])

    def test_missing_or_nonfinite_data_never_passes(self):
        for trace in (self.trace[::2],self.trace[:0],self.trace*np.nan):
            self.assertFalse(assess_trace(trace,self.report,self.profile,full=True)["passed"])

    def test_landing_requires_actual_support_after_flight(self):
        self.trace[36:45,INDEX["contact_left"]]=0;self.trace[36:45,INDEX["contact_right"]]=0
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        self.assertTrue(any(f["check"]=="landing_without_sustained_support" for f in r["failures"]))

    def test_short_support_slip_cannot_hide_below_full_motion_p95(self):
        trace=np.tile(self.trace[:1],(900,1));trace[:,0]=np.arange(900)/30.
        trace[600:630,INDEX["support_speed"]]=2.
        report=dict(self.report,events=[],duration_s=30.)
        r=assess_trace(trace,report,generic_profile(report),full=True)
        self.assertEqual(r["metrics"]["support_speed_p95"],0.)
        self.assertTrue(any(f["check"]=="support_speed_window" for f in r["failures"]))

    def test_support_overspeed_counts_only_required_frames_without_affecting_acceptance(self):
        trace = np.tile(self.trace[:1], (60, 1))
        trace[:, INDEX["seconds"]] = np.arange(60) / 30.
        trace[:10, INDEX["required"]] = 0.
        trace[:12, INDEX["support_speed"]] = 1.2
        trace[12, INDEX["support_speed"]] = .8
        report = dict(self.report, events=[], duration_s=2.)
        profile = generic_profile(report)
        baseline = assess_trace(trace, report, profile)
        measured = assess_trace(trace, report, profile, measure_support_overspeed=True)
        self.assertAlmostEqual(measured["windows"][0]["support_overspeed_fraction"], .10)
        for window in measured["windows"]:
            window.pop("support_overspeed_fraction", None)
        self.assertEqual(measured, baseline)

    def test_short_practice_locates_reset_and_window_losses_without_changing_the_gate(self):
        trace = np.tile(self.trace[:1], (60, 1))
        trace[:, INDEX["seconds"]] = np.arange(60) / 30.
        trace[:, INDEX["swing_required"]] = 1.
        trace[:12, INDEX["swing_error"]] = .10
        trace[:14, INDEX["swing_early_contact"]] = 1.
        trace[:8, INDEX["support_speed"]] = 1.2
        report = dict(self.report, events=[], duration_s=2.)
        profile = generic_profile(report)
        baseline = assess_trace(trace, report, profile)
        measured = assess_trace(trace, report, profile, short_practice=True)
        reset = measured.pop("reset_metrics")
        self.assertAlmostEqual(reset["swing_error_window_m"], .08)
        self.assertAlmostEqual(reset["swing_early_contact_s"], 14 / 30.)
        self.assertAlmostEqual(reset["support_speed_p95"], 1.2)
        self.assertAlmostEqual(measured["windows"][0]["swing_height_failure_s"], .4)
        for window in measured["windows"]:
            window.pop("support_overspeed_fraction", None)
            window.pop("swing_height_failure_s", None)
            window.pop("swing_early_contact_s", None)
        self.assertEqual(measured, baseline)

    def test_baseline_closing_distance_is_enforced_only_for_closing_jumps(self):
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        profile=calibrate_profile(self.report,[dict(results=[dict(completed=True,quality=dict(passed=True),acceptance=r)])],[])
        self.trace[30:36,INDEX["feet_distance"]]=.4
        self.assertFalse(assess_trace(self.trace,self.report,profile,full=True)["passed"])
        self.report["events"][0]["evidence"]["closing_mps"]=-1.
        self.assertTrue(assess_trace(self.trace,self.report,profile,full=True)["passed"])

    def test_profile_is_reference_bound_and_accepts_its_good_baseline(self):
        r=assess_trace(self.trace,self.report,self.profile,full=True)
        profile=calibrate_profile(self.report,[dict(results=[dict(completed=True,quality=dict(passed=True),acceptance=r)])],[])
        self.assertTrue(assess_trace(self.trace,self.report,profile,full=True)["passed"])
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            p=Path(directory)/"profile.json";p.write_text(json.dumps(profile))
            self.assertEqual(resolve_profile(self.report,p),profile)
            with self.assertRaises(ValueError):resolve_profile(dict(self.report,source_sha256="other"),p)


class SelectionTests(unittest.TestCase):
    def make(self):return QualitySelection(generic_profile(dict(source_sha256="test",events=[])),interval=400)

    def test_only_consecutive_coverage_and_full_passes_count(self):
        s=self.make()
        self.assertFalse(s.screen(400,record(kind="coverage"),record()))
        self.assertFalse(s.screen(800,record(kind="coverage"),None));self.assertEqual(s.streak,0)
        for i,ready in ((1200,False),(1600,False),(2000,True)):
            self.assertEqual(s.screen(i,record(kind="coverage"),record()),ready)
        self.assertFalse(s.screen(2800,record(kind="coverage"),record()));self.assertEqual(s.streak,1)

    def test_confirmation_cannot_omit_seeds_or_treat_legacy_quality_as_acceptance(self):
        s=self.make();seeds=[42,43,44]
        with self.assertRaises(ValueError):s.confirm(400,[record()],seeds,"best.pt")
        records=[record(seed=i) for i in seeds];records[1].pop("acceptance_passed")
        self.assertFalse(s.confirm(400,records,seeds,"best.pt")[0]);self.assertIsNone(s.best)
        records=[record(seed=i) for i in seeds];records[1]["acceptance_score"]=float("nan")
        self.assertFalse(s.confirm(400,records,seeds,"best.pt")[0])

    def test_parallel_confirmation_cannot_override_a_failed_continuous_screen(self):
        s=self.make();seeds=[42,43,44]
        s.screen(400,record(False,kind="coverage"),record())
        self.assertFalse(s.confirm(400,[record(seed=i) for i in seeds],seeds,"best.pt")[0])
        self.assertIsNone(s.best);self.assertEqual(s.streak,0)

    def test_best_survives_later_failure_and_near_ties_prefer_earlier(self):
        s=self.make();seeds=[42,43,44]
        self.assertEqual(s.confirm(400,[record(seed=i,score=1.) for i in seeds],seeds,"a.pt"),(True,True))
        self.assertEqual(s.confirm(800,[record(seed=i,score=.99) for i in seeds],seeds,"b.pt"),(True,False))
        s.confirm(1200,[record(False,seed=i) for i in seeds],seeds,"c.pt")
        self.assertEqual(s.best["checkpoint"],"a.pt")
        restored=QualitySelection(s.profile,interval=400,state=s.state_dict())
        self.assertEqual(restored.best,s.best)
        changed=QualitySelection(s.profile,interval=200,state=s.state_dict())
        self.assertEqual(changed.best,s.best)
        self.assertEqual(changed.history[:-1],s.history)
        self.assertEqual(changed.history[-1]["event"],"validation_interval_changed")

    def test_new_confirmation_schedule_preserves_best_and_restarts_the_streak(self):
        s=QualitySelection(self.make().profile, interval=100, patience=3)
        seeds=[42,43,44]
        for iteration in (100,200,300):
            s.screen(iteration,record(kind="coverage"),record())
            s.confirm(iteration,[record(seed=i) for i in seeds],seeds,"best.pt")
        state=s.state_dict();old=copy.deepcopy(state)
        changed=QualitySelection(s.profile,interval=200,patience=2,state=state)
        self.assertTrue(s.manual_review_ready)
        self.assertFalse(changed.manual_review_ready)
        self.assertEqual(changed.streak,0)
        self.assertEqual(changed.best,s.best)
        self.assertEqual(state,old)
        self.assertEqual(changed.history[-1]["previous_patience"],3)
        for iteration, ready in ((400, False), (600, True)):
            changed.screen(iteration,record(kind="coverage"),record())
            changed.confirm(iteration,[record(seed=i) for i in seeds],seeds,"current.pt")
            self.assertEqual(changed.manual_review_ready,ready)
        profile=copy.deepcopy(s.profile);profile["limits"]["leg_p95"]*=2
        with self.assertRaises(ValueError):QualitySelection(profile,interval=500,state=state)

    def test_never_validated_checkpoint_can_resume_with_periodic_checks(self):
        profile=self.make().profile
        saved=QualitySelection(profile,interval=10000).state_dict()
        changed=QualitySelection(profile,interval=500,state=saved)
        self.assertIsNone(changed.best)
        self.assertIsNone(changed.last_iteration)
        self.assertEqual(changed.interval,500)

    def test_manual_review_readiness_tracks_latest_confirmation_and_resumes(self):
        s=self.make();seeds=[42,43,44]
        for iteration in (400,800,1200):
            s.screen(iteration,record(kind="coverage"),record())
            self.assertFalse(s.manual_review_ready)
            s.confirm(iteration,[record(seed=i) for i in seeds],seeds,"best.pt")
        self.assertTrue(s.manual_review_ready)
        restored=QualitySelection(s.profile,interval=400,state=s.state_dict())
        self.assertTrue(restored.manual_review_ready)
        restored.screen(1600,record(kind="coverage"),record())
        self.assertFalse(restored.manual_review_ready)
        restored.confirm(1600,[record(seed=i,passed=i!=43) for i in seeds],seeds,"new.pt")
        self.assertFalse(restored.manual_review_ready)
        self.assertEqual(restored.streak,0)
        self.assertIsNotNone(restored.best)


class WorkflowTests(unittest.TestCase):
    def run_workflow(self,directory,passes,scores,early=True,resume_checkpoint=None,interrupt_at=None,
                     iterations=8,probe_interval=2,start_fraction=0.2,clip_counts=None,sampling_interval=None,
                     long_probe_interval=None,full_probe_interval=None,duration_s=1.,short_strict_fraction=None,
                     focus_window=None,init_full_completed=None,confirmation_interval=None):
        resumed=json.loads(Path(resume_checkpoint).read_text()) if resume_checkpoint else None
        long_probe_interval = long_probe_interval or probe_interval
        full_probe_interval = full_probe_interval or probe_interval
        adaptive_iteration_limit = 20 * max(probe_interval, long_probe_interval, full_probe_interval)
        report=dict(source_sha256="fixture",duration_s=duration_s,control_hz=30.,events=[])
        if focus_window:
            report.update(focus_window_s=focus_window, episode_duration_s=focus_window[1]-focus_window[0])
        progress=NS(set_block=lambda **k:None,status=lambda *a:None,checkpoint_saved=lambda *a:None,
            quality_checked=lambda *a:None,finish=lambda passed:setattr(progress,"passed",passed),
            begin_overhead=lambda *a,**k:None,end_overhead=lambda *a,**k:None,record_overhead=lambda *a,**k:None,
             emit=lambda *a,**k:None,exports=[],checks=[],clip_checks=[],clip_velocity_starts=[],sampling_updates=[],
             short_practice_updates=[],
             curriculum_checked=lambda state:None)
        class Controller:
            reference_velocity_start = AutoJumpController.reference_velocity_start

            def __init__(self,env,report,log):
                self.env=env;self.report=report;self.stage="short";self.progress=0.
                self.selection=None;self.adaptive_curriculum=None;self.probe=None
            def configure(self, progress):
                self.progress = progress
                self.stage = self.adaptive_curriculum.stage if self.adaptive_curriculum else curriculum_stage(progress)
                self.env._auto_jump_strength = 1.
            def update(self):
                progress.sampling_updates.append(runner.current_learning_iteration + 1)
            def update_short_clip_practice(self, record, interval):
                progress.short_practice_updates.append((runner.current_learning_iteration + 1, interval))
            def load_state_dict(self,state):self.progress=state["progress"]
            def save_report(self,i):pass
            def state_dict(self):
                result=dict(progress=self.progress,quality_selection=self.selection.state_dict())
                if self.adaptive_curriculum is not None:result["adaptive_curriculum"]=self.adaptive_curriculum.state_dict()
                return result
            def validate(self,runner,wrapped,full=False,seed=42,**kwargs):
                iteration=runner.current_learning_iteration+1
                reference_velocity = kwargs.get("reference_velocity_start", False)
                if "clip_seconds" in kwargs:
                    progress.clip_checks.append((iteration,self.stage,kwargs["clip_seconds"]))
                    progress.clip_velocity_starts.append(reference_velocity)
                    return clip_record(*clip_counts[iteration], reference_velocity=reference_velocity)
                if reference_velocity:
                    raise AssertionError("The full check and the reset diagnostic must keep their previous initialization")
                progress.checks.append((iteration,full,seed))
                kind="full" if full else "coverage"
                passed=passes.get((iteration,kind,seed),passes.get((iteration,kind),passes.get(iteration,False)))
                return record(passed,seed,"full" if full else "coverage",scores.get(iteration,1.))
            def validate_seeds(self,runner,wrapped,seeds,**kwargs):
                return [self.validate(runner,wrapped,full=True,seed=seed,**kwargs) for seed in seeds]
        class Runner:
            current_learning_iteration=0
            def __init__(self):
                self.current_learning_iteration=resumed["iteration"] if resumed else (init_full_completed or 0)
                self.alg=NS(learning_rate=1.e-4,configure_learning_rate=lambda *a,**k:{})
            def learn(self,num_learning_iterations,**kwargs):
                if iterations is None and self.current_learning_iteration+num_learning_iterations>adaptive_iteration_limit:
                    raise AssertionError("Adaptive training did not stop at the expected acceptance point")
                if interrupt_at and self.current_learning_iteration<interrupt_at<=self.current_learning_iteration+num_learning_iterations:
                    raise KeyboardInterrupt()
                self.current_learning_iteration+=num_learning_iterations-1
            def save(self,path,infos=None):
                Path(path).parent.mkdir(parents=True,exist_ok=True)
                Path(path).write_text(json.dumps(dict(iteration=self.current_learning_iteration,infos=infos)))
        env=NS(reset=lambda:None,step_dt=1/30.)
        wrapped=NS(unwrapped=env)
        cfg=NS(actions=NS(joint_pos=NS(motion_h5_path="unused",motion_window_seconds=1.)),
               events=NS(reset_robot_joints=NS(params={})))
        if focus_window:
            cfg.events.reset_robot_joints.params["reference_velocity_start"] = True
        args=NS(resume=bool(resumed),auto_jump_repair=False,auto_jump_check_starts=None,
            init_full_course=init_full_completed is not None,
            auto_jump_interval=probe_interval,auto_jump_probe_start_fraction=start_fraction,
            auto_long_validation_interval=long_probe_interval,auto_full_validation_interval=full_probe_interval,
            full_confirmation_interval=confirmation_interval or full_probe_interval,
            auto_jump_sampling_interval=sampling_interval or probe_interval,
            auto_short_strict_pass_fraction=short_strict_fraction,
            auto_quality_early_stop=early,auto_validation_record=False,
            seed=42,task="fixture",dance="fixture")
        if iterations is not None:
            args.auto_quality_patience=2
        def save_bundle(path,checkpoint_path,**kwargs):
            progress.exports.append(dict(iteration=json.loads(Path(checkpoint_path).read_text())["iteration"],
                live_params=copy.deepcopy(cfg.events.reset_robot_joints.params),export_params=kwargs["env_cfg"].events.reset_robot_joints.params))
            Path(path).parent.mkdir(parents=True,exist_ok=True);Path(path).write_bytes(Path(checkpoint_path).read_bytes())
        modules={"source.my_task.motion_reference":NS(get_or_create_motion_buffer=lambda *a:NS(num_steps=30,export_reference=lambda:{}))}
        runner = Runner()
        with patch.dict(sys.modules,modules),patch("source.train_workflow.utils.auto_jump_training.AutoJumpController",Controller),\
                patch("source.train_workflow.utils.deployment.save_bundle",save_bundle):
            try:
                _train_auto_impl(runner,wrapped,cfg,NS(max_iterations=iterations),report,directory,args,
                                 resumed["infos"] if resumed else None,progress)
            except KeyboardInterrupt:
                if interrupt_at is None:raise
                progress.interrupted=True
        return report,progress

    def test_full_consolidation_resume_preserves_due_iteration(self):
        settings = dict(iterations=None, probe_interval=125, full_probe_interval=750,
                        confirmation_interval=250, sampling_interval=125, duration_s=90., start_fraction=0.)
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as first, tempfile.TemporaryDirectory(dir=ROOT/"output") as second:
            self.run_workflow(first, {1750: True}, {}, init_full_completed=1000, interrupt_at=1876, **settings)
            _, progress = self.run_workflow(second, {2000: True}, {},
                resume_checkpoint=Path(first)/"model_1874.pt", **settings)
            self.assertEqual([n for n,full,seed in progress.checks if full and seed==42], [2000])
            self.assertTrue(progress.passed)

    def test_full_consolidation_reanchors_after_failed_confirmation(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            _,progress=self.run_workflow(directory,{1750:True,2000:False,2750:True,3000:True},{},
                iterations=None,probe_interval=125,full_probe_interval=750,confirmation_interval=250,
                sampling_interval=125,init_full_completed=1000,duration_s=90.,start_fraction=0.)
            self.assertEqual([n for n,full,seed in progress.checks if full and seed==42],
                             [1750,2000,2750,3000])
            self.assertTrue(progress.passed)

    def test_full_weight_restart_requires_two_new_checks(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            _,progress=self.run_workflow(directory,{25000:True,27000:True},{},
                iterations=None,probe_interval=500,full_probe_interval=2000,
                sampling_interval=250,init_full_completed=23000,duration_s=90.,start_fraction=0.)
            self.assertEqual(progress.clip_checks,[])
            self.assertEqual({n for n,full,seed in progress.checks if full},{25000,27000})
            self.assertTrue(progress.passed)

    def test_full_validation_starts_at_twenty_percent_and_stays_on_the_probe_grid(self):
        self.assertEqual(first_probe_done(10000,500,start_fraction=.2),2000)
        self.assertEqual(first_probe_done(8000,400,start_fraction=.2),1600)
        self.assertEqual(first_probe_done(8,2),2)
        self.assertEqual(first_probe_done(10000,500),500)
        self.assertEqual(first_probe_done(4000,500,start=6000),500)
        self.assertEqual(first_probe_done(1000,500,start=2334),166)
        self.assertEqual(first_probe_done(1000,500,start=3668),332)
        self.assertEqual(first_probe_done(None,500,start=2334),166)
        self.assertEqual(first_probe_done(None, DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL), 125)
        self.assertEqual(first_probe_done(None, DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL, start=2091), 34)
        self.assertIsNone(first_probe_done(10000,0))
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            _,progress=self.run_workflow(directory,{6:True,8:True,10:True},{6:1.,8:1.,10:1.},
                                         iterations=10,probe_interval=2,start_fraction=.5)
            self.assertEqual(sorted({item[0] for item in progress.checks}),[6,8,10])

    def test_adaptive_curriculum_switches_on_clip_quality_and_stops_on_consecutive_full_passes(self):
        clips = {
            125: (18, 20, 14), 250: (18, 20, 13), 375: (17, 20, 14),
            500: (18, 20, 14), 625: (18, 20, 14),
            1125: (19, 20, 15), 1625: (19, 20, 15),
        }
        passes = {2375: True, 3125: True, (3125, "full", 43): False, 3875: True, 4625: True}
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,passes,{},iterations=None,start_fraction=0.,
                clip_counts=clips,probe_interval=DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL,sampling_interval=125,
                long_probe_interval=DEFAULT_ADAPTIVE_LONG_ACCEPTANCE_INTERVAL,
                full_probe_interval=DEFAULT_ADAPTIVE_FULL_ACCEPTANCE_INTERVAL)
            self.assertEqual(progress.clip_checks,[(i,"short",3.) for i in range(125,626,125)]+
                             [(i,"long",12.) for i in (1125,1625)])
            self.assertEqual(progress.short_practice_updates, [(i, 125) for i in range(125, 626, 125)])
            self.assertEqual(progress.sampling_updates, list(range(125,4626,125)))
            self.assertEqual([i for i,full,seed in progress.checks if full and seed==42],[2375,3125,3875,4625])
            self.assertEqual(report["last_validation"]["actual_learning_iterations"],4625)
            self.assertEqual(report["last_validation"]["stop_reason"],"quality_accepted")
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],2375)
            final=json.loads((Path(directory)/"model_4624.pt").read_text())["infos"]["auto_curriculum"]
            self.assertEqual(final["progress"],1.)
            self.assertEqual(final["adaptive_curriculum"]["long_probe_anchor"],625)
            self.assertEqual(final["adaptive_curriculum"]["full_probe_anchor"],1625)
            self.assertEqual(final["adaptive_curriculum"]["transitions"],
                             [dict(iteration=625,from_stage="short",to_stage="long"),
                              dict(iteration=1625,from_stage="long",to_stage="full")])
            self.assertTrue((Path(directory)/"last_checkpoint_validation.json").is_file())
            self.assertTrue(progress.passed)

    def test_independent_short_and_full_intervals_keep_the_default_long_schedule(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report, progress = self.run_workflow(directory, {2500: True, 3500: True}, {},
                iterations=None, start_fraction=0., duration_s=2722/30., sampling_interval=125,
                probe_interval=250, long_probe_interval=DEFAULT_ADAPTIVE_LONG_ACCEPTANCE_INTERVAL,
                full_probe_interval=1000, clip_counts={250: (90, 100, 70), 500: (90, 100, 70),
                                                      1000: (95, 100, 75), 1500: (95, 100, 75)})
            self.assertEqual(progress.clip_checks, [(250, "short", 5.), (500, "short", 5.),
                                                    (1000, "long", 20.), (1500, "long", 20.)])
            self.assertEqual([i for i, full, seed in progress.checks if full and seed == 42], [2500, 3500])
            self.assertEqual(progress.sampling_updates, list(range(125, 3501, 125)))
            self.assertEqual(report["last_validation"]["stop_reason"], "quality_accepted")

    def test_manual_long_handoff_resets_streak_and_anchors_at_resume(self):
        course = AdaptiveCurriculum(0., 500, duration_s=90., full_interval=750)
        course.check_clips(12000, clip_record(145, 152, 107))
        course.start_long_course(12001)
        self.assertIsNone(course.latest)
        self.assertEqual(course.transitions[-1]["reason"], "manual")
        restored = AdaptiveCurriculum(course.progress, 500, course.state_dict(),
                                      duration_s=90., full_interval=750)
        self.assertEqual(restored.next_probe(12001), 12501)
        restored.check_clips(12501, clip_record(114, 120, 90))
        self.assertEqual(restored.stage, "long")
        self.assertEqual(restored.latest["streak"], 1)
        restored.check_clips(13001, clip_record(114, 120, 90))
        self.assertEqual(restored.stage, "full")
        self.assertEqual(restored.next_probe(13001), 13751)

    def test_long_streak_restarts_when_either_gate_fails(self):
        course = AdaptiveCurriculum(.55, 500, duration_s=90.)
        for iteration, ordinary, strict, expected in (
                (500, 95, 75, 1), (1000, 95, 74, 0), (1500, 95, 75, 1),
                (2000, 94, 75, 0), (2500, 95, 75, 1), (3000, 95, 75, 2)):
            self.assertEqual(course.stage, "long")
            self.assertEqual(course.next_probe(iteration - 500), iteration)
            course.check_clips(iteration, clip_record(ordinary, 100, strict))
            self.assertEqual(course.latest["streak"], expected)
        self.assertEqual(course.stage, "full")

    def test_focused_baseline_does_not_count_toward_consecutive_checks(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report, progress = self.run_workflow(directory, {0: True, 2: True, 4: True}, {},
                focus_window=[134.5, 139.5], duration_s=197.13, iterations=None,
                start_fraction=0., full_probe_interval=1000)
            self.assertEqual(progress.checks, [(i, True, seed) for i in (0, 2, 4) for seed in (42, 43, 44)])
            self.assertEqual(report["last_validation"]["actual_learning_iterations"], 4)
            self.assertEqual(report["last_validation"]["stop_reason"], "quality_accepted")
            self.assertTrue((Path(directory)/"focus_baseline.json").is_file())
            self.assertEqual(progress.exports[-1]["export_params"], dict(
                segment_seconds=5., random_start=False, motion_start_seconds=134.5, reference_velocity_start=True))

    def test_adaptive_resume_restores_the_saved_clip_streak(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as first, tempfile.TemporaryDirectory(dir=ROOT/"output") as second:
            _,progress=self.run_workflow(first,{}, {},iterations=None,start_fraction=0.,clip_counts={2:(9,10)},interrupt_at=3)
            self.assertTrue(progress.interrupted)
            report,progress=self.run_workflow(second,{10:True,12:True},{},iterations=None,start_fraction=0.,
                clip_counts={4:(9,10),6:(19,20),8:(19,20)},
                resume_checkpoint=Path(first)/"model_1.pt",sampling_interval=5)
            self.assertEqual(progress.clip_checks,[(4,"short",3.)]+
                             [(i,"long",12.) for i in (6,8)])
            self.assertEqual(progress.sampling_updates, [5, 10])
            self.assertEqual([i for i,full,seed in progress.checks if full and seed==42],[10,12])
            self.assertEqual(report["last_validation"]["actual_learning_iterations"],10)
            self.assertEqual(report["last_validation"]["stop_reason"],"quality_accepted")

    def test_adaptive_resume_uses_the_current_short_schedule_and_strict_default(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as first, tempfile.TemporaryDirectory(dir=ROOT/"output") as second:
            settings = dict(iterations=None, start_fraction=0., long_probe_interval=1000, full_probe_interval=1000,
                            duration_s=90., sampling_interval=250)
            _, progress = self.run_workflow(first, {}, {}, probe_interval=200, short_strict_fraction=.75,
                                          clip_counts={200: (145, 152, 116)}, interrupt_at=201, **settings)
            self.assertTrue(progress.interrupted)
            legacy = Path(first)/"model_199.pt"
            before = json.loads(legacy.read_text())["infos"]["auto_curriculum"]["adaptive_curriculum"]["latest"]
            self.assertEqual((before["strict_required_fraction"], before["streak"]), (.75, 1))
            clips = {250: (145, 152, 106), 375: (145, 152, 107), 500: (145, 152, 107),
                     1500: (119, 123), 2500: (119, 123)}
            _, progress = self.run_workflow(second, {3500: True, 4500: True}, {},
                                          probe_interval=DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL,
                                          resume_checkpoint=legacy, clip_counts=clips, **settings)
            self.assertEqual(progress.clip_checks[:3], [(i, "short", 5.) for i in (250, 375, 500)])
            self.assertEqual(progress.clip_checks[3:], [(i, "long", 20.) for i in (1500, 2500)])
            for iteration, streak in ((250, 0), (375, 1), (500, 2)):
                saved = json.loads((Path(second)/f"model_{iteration-1}.pt").read_text())
                latest = saved["infos"]["auto_curriculum"]["adaptive_curriculum"]["latest"]
                self.assertEqual((latest["required_fraction"], latest["strict_required_fraction"], latest["streak"]),
                                 (.90, .70, streak))

    def test_adaptive_duration_modes_at_both_boundaries(self):
        for duration, short, long, extended in ((60., 3., 12., False), (60. + 1/30., 5., 20., False),
                                                (180., 5., 20., False), (180. + 1/30., 5., 20., True)):
            with self.subTest(duration=duration), tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
                checks = [(i, "short", short) for i in (200, 400)]
                checks += [(i, "long", long) for i in (1400, 2400)]
                if extended:
                    checks += [(i, "extended", 60.) for i in (2650, 2900, 3150)]
                full_start = checks[-1][0]
                passes = {full_start + 1000: True, full_start + 2000: True}
                report, progress = self.run_workflow(directory, passes, {}, iterations=None, start_fraction=0.,
                    duration_s=duration, probe_interval=200, long_probe_interval=1000, full_probe_interval=1000,
                    clip_counts={i: (95, 100) for i, _, _ in checks}, sampling_interval=250)
                self.assertEqual(progress.clip_checks, checks)
                self.assertEqual(progress.clip_velocity_starts, [True] * len(checks))
                self.assertEqual([i for i, full, seed in progress.checks if full and seed == 42], list(passes))
                self.assertEqual(report["last_validation"]["actual_learning_iterations"], full_start + 2000)
                self.assertEqual(report["last_validation"]["stop_reason"], "quality_accepted")

    def test_extended_stage_resume_restores_schedule_and_requires_three_new_passes_after_failure(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as first, tempfile.TemporaryDirectory(dir=ROOT/"output") as second:
            settings = dict(iterations=None, start_fraction=0., duration_s=197.13333333333333,
                            probe_interval=200, long_probe_interval=1000, full_probe_interval=1000, sampling_interval=250)
            clips = {i: (95, 100) for i in (200, 400, 1400, 2400, 2650)}
            _, progress = self.run_workflow(first, {}, {}, clip_counts=clips, interrupt_at=2651, **settings)
            self.assertTrue(progress.interrupted)
            checkpoint = Path(first)/"model_2649.pt"
            saved = json.loads(checkpoint.read_text())["infos"]["auto_curriculum"]["adaptive_curriculum"]
            self.assertEqual((saved["stage"], saved["extended_probe_anchor"], saved["latest"]["streak"]),
                             ("extended", 2400, 1))
            self.assertEqual((saved["long_interval"], saved["extended_interval"]), (1000, 250))
            self.assertEqual(saved["latest"]["acceptance_scope"], REFERENCE_VELOCITY_ACCEPTANCE_SCOPE)
            legacy = copy.deepcopy(saved)
            legacy["long_interval"] = legacy.pop("extended_interval")
            resumed = AdaptiveCurriculum(saved["progress"], 200, legacy, duration_s=settings["duration_s"])
            self.assertEqual(resumed.latest["streak"], 1)
            self.assertEqual(resumed.next_probe(2651), 2900)
            del legacy["latest"]["acceptance_scope"]
            migrated = AdaptiveCurriculum(saved["progress"], 200, legacy, duration_s=settings["duration_s"],
                                          long_interval=1000, full_interval=1000)
            self.assertIsNone(migrated.latest)
            self.assertEqual(migrated.next_probe(2650), 2900)
            with self.assertRaisesRegex(ValueError, "reference-velocity"):
                migrated.check_clips(2900, clip_record(95, 100, reference_velocity=False))
            repeated = (2900, 3150, 3400, 3650, 3900)
            report, progress = self.run_workflow(second, {4900: True, 5900: True}, {}, resume_checkpoint=checkpoint,
                clip_counts={i: (94 if i == 3150 else 95, 100) for i in repeated}, **settings)
            self.assertEqual(progress.clip_checks, [(i, "extended", 60.) for i in repeated])
            self.assertEqual([i for i, full, seed in progress.checks if full and seed == 42], [4900, 5900])
            self.assertEqual(report["last_validation"]["actual_learning_iterations"], 3250)
            self.assertEqual(report["last_validation"]["stop_reason"], "quality_accepted")

    def test_clip_streak_restarts_on_new_interval_and_empty_checks_fail(self):
        valid = clip_record(9, 10)
        before=AdaptiveCurriculum(0.,100)
        before.check_clips(100,valid)
        saved = before.state_dict()
        saved["latest"] = dict(saved["latest"], required_streak=4)
        restored = AdaptiveCurriculum(before.progress, 100, saved)
        self.assertEqual((restored.latest["streak"], restored.latest["required_streak"]), (1, 2))
        after=AdaptiveCurriculum(before.progress,DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL,saved)
        self.assertIsNone(after.latest)
        after.check_clips(250,valid)
        self.assertEqual(after.stage,"short")
        self.assertEqual(after.latest["streak"],1)
        after.check_clips(500, clip_record(0, 0))
        self.assertEqual(after.latest["streak"],0)

    def test_four_pass_checkpoint_records_the_new_two_pass_gate(self):
        record = clip_record(146, 152, 115)
        course = AdaptiveCurriculum(0., 200, duration_s=90., short_strict_fraction=.75)
        course.check_clips(5000, record)
        saved = course.state_dict()
        saved["latest"] = dict(saved["latest"], iteration=5400, streak=3, required_streak=4)
        restored = AdaptiveCurriculum(saved["progress"], 200, saved, duration_s=90., long_interval=500)
        self.assertEqual(restored.stage, "short")
        restored.check_clips(5600, record)
        self.assertEqual((restored.latest["streak"], restored.latest["required_streak"]), (2, 2))
        self.assertEqual(restored.stage, "long")

    def test_saved_short_validations_cut_at_the_resumed_checkpoint(self):
        previous = AdaptiveCurriculum(0., 250, duration_s=197., short_strict_fraction=.70)
        records = [dict(clip_record(298, 331, strict), stage="short", seed=42, episode_seconds=5., iteration=iteration-1)
                   for iteration, strict in ((14000, 216), (14250, 220))]
        for row in records:
            previous.check_clips(row["iteration"] + 1, row)
        saved = previous.state_dict()
        self.assertEqual(previous.stage, "short")
        restored = AdaptiveCurriculum(saved["progress"], 250, saved, duration_s=197.,
                                      long_interval=500, short_strict_fraction=.65)
        with self.assertRaisesRegex(ValueError, "two consecutive"):
            restored.recheck_short_history(saved, records[-1:], 14251, 42)
        with self.assertRaisesRegex(ValueError, "both active gates"):
            restored.recheck_short_history(saved, [dict(records[0], quality_completed=297), records[1]], 14251, 42)
        self.assertEqual(restored.recheck_short_history(saved, records, 14251, 42), [14000, 14250])
        self.assertEqual(restored.stage, "long")
        self.assertEqual(restored.latest["iteration"], 14250)
        self.assertEqual(restored.latest["streak"], 2)
        self.assertEqual(restored.transitions[-1]["iteration"], 14251)
        self.assertEqual(restored.next_probe(14251), 14751)

    def test_clip_pass_requires_both_gates_and_resumes_only_matching_evidence(self):
        course = AdaptiveCurriculum(.55, 200, dict(version=1, stage="long", long_interval=500,
                                                  long_probe_anchor=800),
                                    long_interval=500, long_strict_fraction=.35)
        course.check_clips(1300, clip_record(119, 123, 43))
        self.assertFalse(course.latest["passed"])
        self.assertEqual(course.latest["streak"], 0)
        course.check_clips(1800, clip_record(119, 123, 44))
        self.assertTrue(course.latest["passed"])
        state = course.state_dict()
        restored = AdaptiveCurriculum(.55, 200, state, long_interval=500)
        self.assertEqual(restored.strict_fractions["long"], .35)
        self.assertEqual(restored.latest["streak"], 1)
        restored.check_clips(2300, clip_record(116, 123, 50))
        self.assertFalse(restored.latest["passed"])
        self.assertEqual(restored.latest["streak"], 0)

        changed = AdaptiveCurriculum(.55, 200, state, long_interval=500, long_strict_fraction=.40)
        self.assertIsNone(changed.latest)
        self.assertEqual(changed.next_probe(1800), 2300)
        state["latest"]["acceptance_scope"] = "zero_velocity_reset_diagnostic"
        legacy = AdaptiveCurriculum(.55, 200, state, long_interval=500)
        self.assertIsNone(legacy.latest)
        self.assertEqual(legacy.next_probe(1800), 2300)
        with self.assertRaisesRegex(ValueError, "reference-velocity"):
            legacy.check_clips(2300, clip_record(119, 123, 60, reference_velocity=False))

    def test_resume_updates_legacy_long_default_and_keeps_its_schedule(self):
        course = AdaptiveCurriculum(.55, 250, dict(version=1, stage="long", long_interval=500,
                                                   long_probe_anchor=5250),
                                    duration_s=90., long_interval=500, long_strict_fraction=.25)
        course.check_clips(5750, clip_record(114, 120, 30))
        state = course.state_dict()
        custom = AdaptiveCurriculum(.55, 250, state, duration_s=90., long_interval=500)
        self.assertEqual(custom.strict_fractions["long"], .25)
        del state["strict_clip_defaults"]
        state["strict_clip_fractions"]["short"] = .50
        restored = AdaptiveCurriculum(.55, 250, state, duration_s=90., long_interval=500)
        self.assertEqual(restored.strict_fractions, {"short": .70, "long": .75})
        self.assertIsNone(restored.latest)
        self.assertEqual(restored.next_probe(5751), 6250)
        restored.check_clips(6250, clip_record(114, 120, 89))
        self.assertEqual(restored.latest["streak"], 0)
        restored.check_clips(6750, clip_record(114, 120, 90))
        self.assertEqual(restored.latest["streak"], 1)

    def test_previous_default_gates_do_not_carry_a_pass_into_the_new_course(self):
        for stage, progress, qualified, strict, next_probe in (
                ("short", 0., 90, 80, 1000), ("long", .55, 95, 70, 1000)):
            with self.subTest(stage=stage):
                previous = AdaptiveCurriculum(progress, 500, duration_s=90., long_interval=500,
                                              short_strict_fraction=.80, long_strict_fraction=.70)
                previous.check_clips(500, clip_record(qualified, 100, strict))
                state = previous.state_dict()
                state["strict_clip_defaults"] = {"short": .80, "long": .70}
                self.assertEqual(state["latest"]["streak"], 1)
                restored = AdaptiveCurriculum(state["progress"], 500, state, duration_s=90.)
                self.assertEqual(restored.strict_fractions, {"short": .70, "long": .75})
                self.assertIsNone(restored.latest)
                self.assertEqual(restored.next_probe(500), next_probe)
                restored.check_clips(next_probe, clip_record(qualified, 100))
                self.assertEqual(restored.stage, stage)
                self.assertEqual(restored.latest["streak"], 1)

    def test_legacy_clip_transition_keeps_its_original_evidence(self):
        transition = dict(iteration=300, from_stage="short", to_stage="long")
        saved = dict(version=1, interval=100, progress=.55, stage="long", transitions=[transition],
                     latest=dict(iteration=300, stage="short", streak=3, required_streak=3))
        restored = AdaptiveCurriculum(saved["progress"], 100, saved)
        self.assertEqual(restored.latest["required_streak"], 3)
        restored.check_clips(400, clip_record(19, 20))
        self.assertEqual(restored.transitions, [transition])
        self.assertEqual((restored.latest["streak"], restored.latest["required_streak"]), (1, 2))

    def test_long_interval_migration_restarts_the_long_streak_and_persists_the_schedule(self):
        transition = dict(iteration=800, from_stage="short", to_stage="long")
        legacy = dict(version=1, interval=200, progress=.55, stage="long", transitions=[transition],
                      latest=dict(iteration=1000, stage="long", streak=1, required_streak=3))
        migrated = AdaptiveCurriculum(.55, 200, legacy, long_interval=500)
        self.assertIsNone(migrated.latest)
        self.assertEqual(migrated.next_probe(1101), 1601)
        restored = AdaptiveCurriculum(.55, 200, migrated.state_dict(), long_interval=500)
        self.assertEqual(restored.transitions, [transition])
        self.assertEqual(restored.next_probe(1300), 1601)
        restored.check_clips(1601, clip_record(19, 20))
        self.assertEqual(restored.latest["streak"], 1)
        self.assertEqual(restored.next_probe(1601), 2101)

    def test_previous_twelve_second_pass_does_not_count_as_twenty_seconds(self):
        legacy = dict(version=1, interval=200, long_interval=500, long_probe_anchor=800, stage="long",
                      latest=dict(iteration=1300, stage="long", streak=1, required_streak=3))
        migrated = AdaptiveCurriculum(.55, 200, legacy, duration_s=100., long_interval=500)
        self.assertEqual(migrated.stage, "long")
        self.assertEqual(migrated.clip_gates["long"][0], 20.)
        self.assertIsNone(migrated.latest)
        self.assertEqual(migrated.next_probe(1390), 1800)

    def test_full_interval_migration_reanchors_only_once(self):
        transition = dict(iteration=6400, from_stage="long", to_stage="full")
        long_result = dict(iteration=6400, stage="long", streak=3, required_streak=3)
        legacy = dict(version=1, interval=200, progress=.85, stage="full", transitions=[transition], latest=long_result)
        migrated = AdaptiveCurriculum(.85, 200, legacy, full_interval=1000)
        self.assertEqual(migrated.next_probe(7200), 8200)
        saved = migrated.state_dict()
        saved.pop("long_interval")
        saved.pop("long_probe_anchor")
        restored = AdaptiveCurriculum(.85, 200, saved, duration_s=197.13, long_interval=500, full_interval=1000)
        self.assertEqual(restored.stage, "full")
        self.assertEqual(restored.transitions, [transition])
        self.assertEqual(restored.latest, long_result)
        self.assertEqual(restored.next_probe(7500), 8200)
        self.assertEqual(restored.next_probe(8200), 9200)

    def test_off_grid_budget_keeps_last_scheduled_acceptance(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,{2:True,4:True,5:True},{2:1.,4:.8,5:.5},iterations=5)
            self.assertEqual(sorted({item[0] for item in progress.checks}),[2,4])
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],4)
            self.assertTrue((Path(directory)/"model_4.pt").exists())
            self.assertFalse((Path(directory)/"last_checkpoint_validation.json").exists())

    def test_short_budget_never_qualifies_untested_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,{1:True},{1:.5},iterations=1)
            self.assertEqual(progress.checks,[])
            self.assertFalse(report["last_validation"]["full_rollouts_completed"])
            self.assertIsNone(report["last_validation"]["evaluated_completed_iterations"])
            self.assertTrue((Path(directory)/"deploy/deployment_unqualified.pt").exists())

    def test_qualified_near_ties_continue_to_limit_even_with_legacy_early_stop_flag(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,{2:True,4:True,6:True,8:True},{2:1.,4:.99,6:.99,8:.99})
            self.assertEqual(report["last_validation"]["actual_learning_iterations"],8)
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],2)
            deployed=json.loads((Path(directory)/"deploy/deployment.pt").read_text())
            last=json.loads((Path(directory)/"model_7.pt").read_text())
            self.assertEqual(deployed["iteration"],1);self.assertEqual(last["iteration"],7)
            self.assertEqual(report["last_validation"]["stop_reason"],"iteration_limit")
            for iteration in (2,4,6,8):
                for seed in (42,43,44):self.assertEqual(progress.checks.count((iteration,True,seed)),1)
            self.assertTrue(progress.passed)

    def test_later_improvements_update_best_and_export_during_training(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,{2:True,4:True,6:True,8:True},{2:1.,4:.8,6:.7,8:.6})
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],8)
            self.assertEqual([x["iteration"] for x in progress.exports],[1,3,5,7,7])
            for exported in progress.exports[:-1]:
                self.assertEqual(exported["live_params"],{})
                self.assertEqual(exported["export_params"]["motion_start_seconds"],0.)

    def test_best_bundle_is_already_usable_when_user_interrupts_before_limit(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            _,progress=self.run_workflow(directory,{2:True,4:True},{2:1.,4:.8},interrupt_at=5)
            self.assertTrue(progress.interrupted)
            deployed=json.loads((Path(directory)/"deploy/deployment.pt").read_text())
            alias=json.loads((Path(directory)/"best/model_best.pt").read_text())
            self.assertEqual(deployed["iteration"],3);self.assertEqual(alias["iteration"],3)
            self.assertTrue((Path(directory)/"auto_validation.json").exists())
            self.assertFalse((Path(directory)/"model_7.pt").exists())

    def test_ceiling_rolls_back_to_qualified_best_when_latest_model_regresses(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,{2:True,4:True},{2:1.,4:.8},early=False)
            self.assertEqual(report["last_validation"]["actual_learning_iterations"],8)
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],4)
            self.assertEqual(json.loads((Path(directory)/"deploy/deployment.pt").read_text())["iteration"],3)
            self.assertTrue(progress.passed)

    def test_no_qualified_model_cannot_export_a_success_bundle(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            report,progress=self.run_workflow(directory,{},{} )
            self.assertFalse(progress.passed)
            self.assertFalse((Path(directory)/"deploy/deployment.pt").exists())
            self.assertTrue((Path(directory)/"deploy/deployment_unqualified.pt").exists())

    def test_parallel_failure_of_another_seed_updates_status_and_retains_earlier_best(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            passes={2:True,4:True,6:True,8:True,(4,"full",43):False,(6,"full",42):False,(8,"full",44):False}
            report,progress=self.run_workflow(directory,passes,{2:1.,4:.8,6:.7,8:.6})
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],2)
            selection=json.loads((Path(directory)/"quality_selection.json").read_text())
            self.assertFalse(selection["latest"]["confirmed"]);self.assertEqual(selection["streak"],0)
            for iteration in (2,4,6,8):
                for seed in (42,43,44):self.assertEqual(progress.checks.count((iteration,True,seed)),1)

    def test_reset_failure_does_not_reject_verified_continuous_runtime_windows(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            passes={2:True,4:True,(2,"coverage"):False,(4,"coverage"):False}
            report,progress=self.run_workflow(directory,passes,{2:1.,4:1.})
            self.assertTrue(progress.passed)
            self.assertEqual(report["last_validation"]["stop_reason"],"iteration_limit")

    def test_resume_keeps_frozen_profile_and_copies_best_to_the_new_run(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as original, tempfile.TemporaryDirectory(dir=ROOT/"output") as resumed:
            self.run_workflow(original,{2:True,4:True},{2:1.,4:.99})
            report,progress=self.run_workflow(resumed,{}, {},resume_checkpoint=Path(original)/"model_3.pt")
            self.assertTrue(progress.passed)
            self.assertEqual(report["last_validation"]["selected_completed_iterations"],2)
            self.assertTrue((Path(resumed)/"best/model_best.pt").exists())
            self.assertTrue(Path(report["last_validation"]["selected_checkpoint"]).is_relative_to(resumed))

    def test_keyboard_interrupt_is_handled_so_caller_can_close_simulator(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            logger=NS(log=lambda **kwargs:None)
            env=NS()
            runner=NS(logger=logger,current_learning_iteration=0)
            args=NS(resume=False,auto_jump_interval=400)
            with patch("source.train_workflow.utils.auto_jump_training._train_auto_impl",side_effect=KeyboardInterrupt):
                train_auto(runner,NS(unwrapped=env),None,NS(max_iterations=8000),dict(duration_s=83.),directory,args)
            self.assertFalse(hasattr(env,"_auto_training_progress"))
            state=json.loads((Path(directory)/"training_status.json").read_text(encoding="utf-8"))
            self.assertEqual(state["phase"],"stopped")

    def test_atomic_best_alias_does_not_replace_a_valid_file_with_a_partial_copy(self):
        from source.train_workflow.utils.deployment import atomic_copy_file
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as directory:
            source=Path(directory)/"new.pt";target=Path(directory)/"best.pt"
            source.write_bytes(b"new");target.write_bytes(b"old")
            with patch("source.train_workflow.utils.deployment.shutil.copyfile",side_effect=OSError("interrupted copy")):
                with self.assertRaises(OSError):atomic_copy_file(source,target)
            self.assertEqual(target.read_bytes(),b"old")
            atomic_copy_file(source,target)
            self.assertEqual(target.read_bytes(),b"new")
            self.assertFalse(list(Path(directory).glob("*.tmp")))


if __name__=="__main__":unittest.main()
