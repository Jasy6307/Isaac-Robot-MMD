"""A bounded share of short clips can revisit repeated formal validation losses."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from source.train_workflow.utils.difficulty_sampling import bounded_probabilities, sampling_bounds
from source.train_workflow.utils.quality_selection import (
    DEFAULT_SWING_LIMITS,
    SHORT_RESET_DIAGNOSTIC_SECONDS,
    SWING_HEIGHT_FAILURE_LIMIT_S,
    SWING_WINDOW_ERROR_LIMIT_M,
)


PRACTICE_SHARES = dict(incomplete=.02, support_overspeed=.04, swing_height=.03, early_contact=.01)
COMPLETION_FRACTION = .90
STABLE_CHECKS = 2
WINDOW_LEAD_SECONDS = .5
QUALITY_CHECKS = {
    "support_overspeed": ("support_speed_window", "support_speed_p95"),
    "swing_height": ("swing_error_window_m", "swing_height_failure_s"),
    "early_contact": ("swing_early_contact_fraction", "swing_early_contact_s"),
}


@dataclass(frozen=True)
class ShortPracticePlan:
    bucket_probabilities: np.ndarray
    baseline_weights: np.ndarray
    starts_s: np.ndarray
    practice_weights: np.ndarray
    issue_shares: dict[str, float]


class ShortClipPractice:
    def __init__(self, duration_s, control_hz):
        self.duration_s, self.control_hz = duration_s, control_hz
        self.iteration = None
        self.validation_layout = None
        self.completion_streak = 0
        self.ready = False
        self.previous_bad = set()
        self.previous_clean = set()
        self.priorities = {}

    def update(self, record, profile, interval):
        iteration = record["iteration"] + 1
        if self.iteration is not None and iteration <= self.iteration:
            return
        trials = record["results"]
        start_steps = [trial.get("start_step", round(trial["start_s"] * self.control_hz)) for trial in trials]
        layout = (record["seed"], round(record["episode_seconds"] * self.control_hz),
                  tuple(sorted(set(start_steps))))
        if layout != self.validation_layout:
            self.ready = False
            self.priorities.clear()
        if layout != self.validation_layout or self.iteration != iteration - interval:
            self.completion_streak = 0
            self.previous_bad.clear()
            self.previous_clean.clear()
        self.validation_layout = layout
        self.iteration = iteration
        tested = record["tested"]
        finished = tested > 0 and record["completed"] >= COMPLETION_FRACTION * tested
        self.completion_streak = min(STABLE_CHECKS, self.completion_streak + 1) if finished else 0
        self.ready = self.ready or self.completion_streak >= STABLE_CHECKS
        observed, losses = self._observations(trials, start_steps, profile)
        bad = {key for key, failed in observed.items() if failed}
        clean = observed.keys() - bad
        if self.ready:
            for key in bad & self.previous_bad:
                self.priorities[key] = 1.
            for key in clean & self.previous_clean & self.priorities.keys():
                weight = .5 * self.priorities[key]
                if weight >= .125:
                    self.priorities[key] = weight
                else:
                    del self.priorities[key]
        self.previous_bad = bad
        # Retain the first clean observation of every active target for recovery.
        self.previous_clean = clean & self.priorities.keys()
        record["short_clip_practice"] = dict(
            ready=self.ready, completion_streak=self.completion_streak, failed_clips=losses,
            repeated_windows=sum(key[0] == "window" for key in self.priorities),
            repeated_starts=sum(key[0] == "reset" for key in self.priorities),
        )

    def _observations(self, trials, start_steps, profile):
        dt = 1. / self.control_hz
        by_window = defaultdict(dict)
        reset_observations = {}
        ends = []
        termination_windows = {key[2] for key in self.priorities if key[:2] == ("window", "incomplete")}
        losses = dict.fromkeys(PRACTICE_SHARES, 0)
        swing_limits = dict(DEFAULT_SWING_LIMITS, **profile.get("swing_limits", {}))
        reset_limits = {
            "support_speed_p95": profile["limits"]["support_speed_p95"],
            "swing_error_window_m": SWING_WINDOW_ERROR_LIMIT_M,
            "swing_early_contact_fraction": swing_limits["early_contact_fraction"],
            "swing_height_failure_s": SWING_HEIGHT_FAILURE_LIMIT_S,
            "swing_early_contact_s": swing_limits["early_contact_s"],
        }
        for trial, step in zip(trials, start_steps):
            start = step * dt
            elapsed = round((trial["reached_s"] - trial["start_s"]) * self.control_hz) * dt
            end = start + elapsed
            incomplete = not trial["completed"]
            ends.append((step, start, end, incomplete))
            losses["incomplete"] += incomplete
            key = "incomplete", step
            reset_observations[key] = reset_observations.get(key, False) or (
                incomplete and elapsed <= SHORT_RESET_DIAGNOSTIC_SECONDS + 1.e-6)
            if incomplete:
                k = math.floor(2. * end + 1.e-6)
                termination_windows.update(kk for kk in (k - 1, k) if kk >= 0)

            acceptance = trial.get("acceptance", {})
            failures = acceptance.get("failures", [])
            failure_names = {failure["check"] for failure in failures}
            failed_windows = {(failure["check"], round(2. * failure["time_s"])) for failure in failures
                              if failure.get("time_s") is not None}
            reset = acceptance.get("reset_metrics", {})
            for issue, checks in QUALITY_CHECKS.items():
                failed = not failure_names.isdisjoint(checks)
                losses[issue] += failed
                metrics = ("support_speed_p95",) if issue == "support_overspeed" else checks
                samples = [(name, reset[name]) for name in metrics if reset.get(name) is not None]
                if samples:
                    key = issue, step
                    reset_observations[key] = reset_observations.get(key, False) or (
                        failed and any(value > reset_limits[name] + 1.e-7 for name, value in samples))

            for window in acceptance.get("windows", []):
                lo = window["start_s"]
                if lo < start + WINDOW_LEAD_SECONDS - 1.e-6 or window["samples"] < round(.8 * self.control_hz):
                    continue
                k = round(2. * lo)
                for issue, (local_check, clip_check) in QUALITY_CHECKS.items():
                    duration = window.get(clip_check) if issue != "support_overspeed" else None
                    if window.get(local_check) is None and duration is None:
                        continue
                    failed = (local_check, k) in failed_windows
                    if duration is not None and clip_check in failure_names:
                        failed = failed or duration > reset_limits[clip_check] + 1.e-7
                    if issue == "support_overspeed" and clip_check in failure_names and not failed:
                        fraction = window.get("support_overspeed_fraction")
                        if fraction is None:
                            continue
                        failed = fraction >= .05
                    witnesses = by_window[issue, k]
                    witnesses[step] = witnesses.get(step, False) or failed

        for k in termination_windows:
            lo = .5 * k
            for step, start, end, incomplete in ends:
                fell_here = incomplete and lo <= end < lo + 1.
                if start + WINDOW_LEAD_SECONDS <= lo + 1.e-6 and (fell_here or end >= lo + 1. - 1.e-6):
                    witnesses = by_window["incomplete", k]
                    witnesses[step] = witnesses.get(step, False) or fell_here

        observed = {("window", issue, k): sum(witnesses.values()) >= 2
                    for (issue, k), witnesses in by_window.items() if len(witnesses) >= 2}
        for (issue, step), failed in reset_observations.items():
            middle = step * dt + SHORT_RESET_DIAGNOSTIC_SECONDS / 2.
            k = math.floor(2. * middle)
            other_context_failed = any(any(by_window[issue, kk].values()) for kk in (k - 1, k))
            observed["reset", issue, step] = failed and not other_context_failed
        return observed, losses

    def _starts(self, kind, position, length):
        max_start = max(0., self.duration_s - length)
        if max_start == 0.:
            return ()
        if kind == "reset":
            return (position,) if position <= round(max_start * self.control_hz) else ()
        lo = position / 2.
        hi = min(lo + 1., self.duration_s)
        earliest = max(0., hi - length)
        latest = min(max_start, max(0., lo - min(1.5, length / 3.)))
        first, last = math.ceil(earliest - 1.e-6), math.floor(latest + 1.e-6)
        if first <= last:
            return tuple(round(s * self.control_hz) for s in range(first, last + 1))
        first_step = math.ceil(earliest * self.control_hz - 1.e-6)
        last_step = math.floor(latest * self.control_hz + 1.e-6)
        return (last_step,) if first_step <= last_step else ()

    def plan(self, base):
        if not self.ready or not self.priorities:
            return None
        length = self.validation_layout[1] / self.control_hz
        proposals = defaultdict(lambda: np.zeros(len(PRACTICE_SHARES)))
        for column, (issue, share) in enumerate(PRACTICE_SHARES.items()):
            targets = defaultdict(float)
            peak = 0.
            for (kind, problem, position), weight in sorted(self.priorities.items()):
                if problem == issue and (starts := self._starts(kind, position, length)):
                    peak = max(peak, weight)
                    for step in starts:
                        targets[step] += weight / len(starts)
            if targets:
                scale = share * peak / sum(targets.values())
                for step, weight in targets.items():
                    proposals[step][column] = weight * scale
        if not proposals:
            return None

        base = np.asarray(base, dtype=float)
        base = base / base.sum()
        bins = len(base)
        floor, cap = sampling_bounds(bins)
        starts = np.minimum(np.asarray(sorted(proposals)) / self.control_hz, self.duration_s - length)
        # Use the original sampler's bins, whose reset times are centered 0.6 s before the bin.
        buckets = np.rint(starts + .6).astype(int).clip(0, bins - 1)
        extras = np.asarray([proposals[step] for step in sorted(proposals)])
        baseline_share = 1. - sum(PRACTICE_SHARES.values())
        minimum = np.maximum(baseline_share * base, floor)
        extras *= min(1., (1. - minimum.sum()) / extras.sum())
        bucket_mass = np.bincount(buckets, weights=extras.sum(axis=1), minlength=bins)
        available = cap - minimum[buckets]
        extras *= np.minimum(1., available / bucket_mass[buckets])[:, None]
        practice_weights = extras.sum(axis=1)
        bucket_mass = np.bincount(buckets, weights=practice_weights, minlength=bins)
        effective = bounded_probabilities(base, minimum + bucket_mass, cap)
        return ShortPracticePlan(effective, effective - bucket_mass, starts, practice_weights,
                                 dict(zip(PRACTICE_SHARES, extras.sum(axis=0).tolist())))

    def state_dict(self):
        return dict(version=1, iteration=self.iteration, validation_layout=self.validation_layout,
                    completion_streak=self.completion_streak, ready=self.ready,
                    previous_bad=sorted(self.previous_bad), previous_clean=sorted(self.previous_clean),
                    priorities=[(*key, weight) for key, weight in sorted(self.priorities.items())])

    def restore(self, saved):
        if saved.get("version") != 1:
            raise ValueError("Invalid short clip practice state")
        layout = saved["validation_layout"]
        self.validation_layout = (layout[0], layout[1], tuple(layout[2])) if layout is not None else None
        self.iteration = saved["iteration"]
        self.completion_streak = saved["completion_streak"]
        self.ready = saved["ready"]
        self.previous_bad = {tuple(key) for key in saved["previous_bad"]}
        self.previous_clean = {tuple(key) for key in saved["previous_clean"]}
        self.priorities = {(kind, issue, position): weight for kind, issue, position, weight in saved["priorities"]}
        if any(kind not in ("window", "reset") or issue not in PRACTICE_SHARES or position < 0
               for kind, issue, position in self.priorities.keys() | self.previous_bad | self.previous_clean):
            raise ValueError("Invalid short clip practice target")
        if any(not 0. < weight <= 1. for weight in self.priorities.values()):
            raise ValueError("Invalid short clip practice weight")
