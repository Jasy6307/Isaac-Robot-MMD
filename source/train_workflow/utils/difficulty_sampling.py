"""Allocate local practice according to repeated errors in validation windows."""
from __future__ import annotations

import math

import numpy as np

from source.train_workflow.utils.dance_curriculum import CLIP_PATIENCE_BY_STAGE
from source.train_workflow.utils.quality_selection import DEFAULT_SWING_LIMITS, SWING_WINDOW_ERROR_LIMIT_M


COMPONENT_METRICS = {
    "posture": ("leg_window", "height_window", "tilt_window", "excess_height_window", "excess_vz_window"),
    "support": ("support_speed_window", "support_air_fraction"),
    "swing": ("swing_error_window_m",),
    "contact_timing": ("swing_early_contact_fraction",),
}
COMPONENT_NAMES = tuple(COMPONENT_METRICS)
UNIFORM_SHARE = .4
MAX_UNIFORM_MULTIPLIER = 5.
FULL_PRIORITY_RATIO = 3.
PRIORITY_BUDGET = .5


def sampling_bounds(bins):
    floor = UNIFORM_SHARE / bins
    return floor, min(MAX_UNIFORM_MULTIPLIER / bins, 1. - (bins - 1) * floor)


def bounded_probabilities(base, minimum, cap):
    """Distribute the unreserved mass in proportion to the base weights."""
    low, high = 0., cap / float(np.min(base))
    for _ in range(40):
        scale = (low + high) / 2.
        weights = np.clip(base * scale, minimum, cap)
        if weights.sum() < 1.:
            low = scale
        else:
            high = scale
    weights = np.clip(base * high, minimum, cap)
    return weights / weights.sum()


class ValidationDifficulty:
    def __init__(self, bins):
        self.ratios = np.zeros((bins, len(COMPONENT_NAMES)))
        self.iteration = None

    def update(self, records, profile, control_hz):
        """Use agreement across seeds or clip resets, retaining unobserved evidence."""
        limits = dict(profile["limits"], swing_error_window_m=SWING_WINDOW_ERROR_LIMIT_M,
                      swing_early_contact_fraction=profile.get("swing_limits", {}).get(
                          "early_contact_fraction", DEFAULT_SWING_LIMITS["early_contact_fraction"]))
        trials = []
        for record in records:
            for trial in record.get("results", []):
                ratios = np.full_like(self.ratios, np.nan)
                for window in trial.get("acceptance", {}).get("windows", []):
                    samples = window.get("samples", 0)
                    if samples < round(.8 * control_hz):
                        continue
                    start, end = window["start_s"], window["end_s"]
                    lo, hi = max(0, math.floor(start)), min(len(ratios), math.ceil(end - 1.e-5))
                    if lo >= hi:
                        continue
                    calibrated = profile.get("windows", {}).get(f"{start:.1f}", {})
                    if samples < round(.9 * control_hz):
                        calibrated = {}
                    for index, fields in enumerate(COMPONENT_METRICS.values()):
                        values = [window[name] / min(limits[name], calibrated.get(name, limits[name]))
                                  for name in fields if window.get(name) is not None]
                        if values:
                            ratios[lo:hi, index] = np.fmax(ratios[lo:hi, index], max(values))
                trials.append(ratios)
        if len(trials) < 2:
            return
        trials = np.stack(trials)
        counts = np.isfinite(trials).sum(axis=0)
        repeated = counts >= 2
        observed = np.sort(trials[:, repeated], axis=0)
        self.ratios[repeated] = observed[(counts[repeated] - 1) // 2, np.arange(observed.shape[1])]
        if repeated.any():
            self.iteration = records[0]["iteration"] + 1

    def probabilities(self, base):
        """Reserve priority mass and normalize without diluting the strongest bins."""
        severity = self.ratios.max(axis=1)
        bins = len(base)
        floor, cap = sampling_bounds(bins)
        if not np.any(severity > 1.) and np.max(base) <= cap:
            return base
        base = np.asarray(base, dtype=float)
        intensity = np.clip((severity - 1.) / (FULL_PRIORITY_RATIO - 1.), 0., 1.)
        order = np.argsort(-severity, kind="stable")
        extra = (cap - floor) * intensity[order]
        remaining = np.maximum(0., PRIORITY_BUDGET - (np.cumsum(extra) - extra))
        minimum = np.full(bins, floor)
        minimum[order] += np.minimum(extra, remaining)

        return bounded_probabilities(base, minimum, cap)

    def state_dict(self):
        return dict(version=1, iteration=self.iteration, components={
            name: self.ratios[:, i].tolist() for i, name in enumerate(COMPONENT_NAMES)
        })

    def restore(self, saved, history, stage, profile, control_hz):
        if saved is not None:
            components = dict(saved.get("components", {}))
            # The experimental direct overspeed boost is outside the baseline.
            components.pop("short_support_overspeed", None)
            if saved.get("version") != 1 or set(components) != set(COMPONENT_NAMES):
                raise ValueError("Invalid validation difficulty state")
            ratios = np.asarray([components[name] for name in COMPONENT_NAMES], dtype=float).T
            if ratios.shape != self.ratios.shape or not np.isfinite(ratios).all() or (ratios < 0.).any():
                raise ValueError("Invalid validation difficulty ratios")
            self.ratios[:] = ratios
            self.iteration = saved.get("iteration")
            return
        if stage == "full":
            full = [record for record in history if record.get("kind") == "full"]
            if full:
                iteration = full[-1]["iteration"]
                replicas = {record["seed"]: record for record in full if record["iteration"] == iteration}
                if len(replicas) >= 2:
                    self.update(list(replicas.values()), profile, control_hz)
                    return
        for record in reversed(history):
            if record.get("kind") == "coverage" and record.get("stage") in CLIP_PATIENCE_BY_STAGE:
                self.update([record], profile, control_hz)
                return
