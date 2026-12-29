"""Validation scheduling and clip readiness for G1 dance training."""
from __future__ import annotations


DANCE_WORKFLOW_VERSION = "V5"
DEFAULT_DANCE_SAMPLING_INTERVAL = 125
DEFAULT_FIXED_ACCEPTANCE_INTERVAL = 250
DEFAULT_ADAPTIVE_ACCEPTANCE_INTERVAL = 125
DEFAULT_ADAPTIVE_LONG_ACCEPTANCE_INTERVAL = 500
DEFAULT_ADAPTIVE_EXTENDED_ACCEPTANCE_INTERVAL = 250
DEFAULT_ADAPTIVE_FULL_ACCEPTANCE_INTERVAL = 750
DEFAULT_ADAPTIVE_FULL_PATIENCE = 2
DEFAULT_FIXED_FULL_PATIENCE = 3
REFERENCE_VELOCITY_CLIP_STAGES = ("short", "long", "extended")
REFERENCE_VELOCITY_ACCEPTANCE_SCOPE = "reference_velocity_reset_diagnostic"
DEFAULT_STRICT_CLIP_FRACTIONS = {"short": .70, "long": .75}
LEGACY_STRICT_CLIP_DEFAULTS = {"short": .50, "long": .25}
SHORT_TRACKING_PROGRESS_TARGET = .90
STAGE_STARTS = {"short": 0.0, "long": 0.55, "extended": 0.70, "full": 0.85}
STAGE_NAMES = {"short": "短片段学习", "long": "长片段衔接", "extended": "超长片段", "full": "整段训练"}
CLIP_GATES = {"short": (3.0, 0.90, "long"), "long": (12.0, 0.95, "full")}
CLIP_PATIENCE_BY_STAGE = {"short": 2, "long": 2, "extended": 3}


def adaptive_clip_gates(duration_s):
    """Select the clip stages from the reference duration before any end hold."""
    if duration_s <= 60.0:
        return dict(CLIP_GATES)
    extended = duration_s > 180.0
    long_fraction = CLIP_GATES["long"][1]
    gates = {"short": (5.0, CLIP_GATES["short"][1], "long"),
             "long": (20.0, long_fraction, "extended" if extended else "full")}
    if extended:
        gates["extended"] = (60.0, long_fraction, "full")
    return gates


def curriculum_stage(progress):
    if not 0 <= progress <= 1:
        raise ValueError("Progress must be in [0,1]")
    return "short" if progress < STAGE_STARTS["long"] else "long" if progress < STAGE_STARTS["full"] else "full"


class AdaptiveCurriculum:
    def __init__(self, progress, interval, state=None, *, duration_s=None, long_interval=None,
                 extended_interval=None, full_interval=None, short_strict_fraction=None, long_strict_fraction=None):
        saved = state if state and state.get("version") == 1 else {}
        saved_fractions = saved.get("strict_clip_fractions", {})
        saved_defaults = saved.get("strict_clip_defaults", LEGACY_STRICT_CLIP_DEFAULTS)
        overrides = {"short": short_strict_fraction, "long": long_strict_fraction}
        self.strict_fractions = DEFAULT_STRICT_CLIP_FRACTIONS.copy()
        for stage, override in overrides.items():
            if override is not None:
                self.strict_fractions[stage] = float(override)
            elif stage in saved_fractions and saved_fractions[stage] != saved_defaults.get(stage):
                # Keep custom thresholds while moving previous defaults to the current gates.
                self.strict_fractions[stage] = float(saved_fractions[stage])
        if not all(0.0 <= fraction <= 1.0 for fraction in self.strict_fractions.values()):
            raise ValueError("Strict clip pass fractions must be between zero and one")
        self.reference_seconds = duration_s
        self.clip_gates = dict(CLIP_GATES) if duration_s is None else adaptive_clip_gates(duration_s)
        self.intervals = {
            "short": int(interval),
            "long": int(DEFAULT_ADAPTIVE_LONG_ACCEPTANCE_INTERVAL if long_interval is None else long_interval),
            "full": int(interval if full_interval is None else full_interval),
        }
        if "extended" in self.clip_gates:
            self.intervals["extended"] = int(
                DEFAULT_ADAPTIVE_EXTENDED_ACCEPTANCE_INTERVAL if extended_interval is None else extended_interval
            )
        if min(self.intervals.values()) < 1:
            raise ValueError("Adaptive curriculum requires positive validation intervals")
        self.progress = float(progress)
        self.stage = curriculum_stage(self.progress)
        self.probe_anchors = dict.fromkeys(self.intervals)
        self.probe_anchors["short"] = 0
        self.latest = None
        self.transitions = []
        if state and state.get("version") == 1:
            if state.get("stage") in self.intervals:
                self.stage = state["stage"]
            self.transitions = list(state.get("transitions", []))
            saved_intervals = {
                "short": state.get("interval"),
                "long": state.get("long_interval", state.get("interval")),
                # Earlier checkpoints shared one interval for long and extended clips.
                "extended": state.get("extended_interval", state.get("long_interval")),
                "full": state.get("full_interval"),
            }
            if saved_intervals["long"] == self.intervals["long"]:
                # Legacy long clips were checked on the same cumulative grid as short clips.
                self.probe_anchors["long"] = state.get("long_probe_anchor", 0)
            if saved_intervals["full"] == self.intervals["full"]:
                self.probe_anchors["full"] = state.get("full_probe_anchor")
            if "extended" in self.intervals and saved_intervals["extended"] == self.intervals["extended"]:
                self.probe_anchors["extended"] = state.get("extended_probe_anchor")
            stage = self.stage
            latest = state.get("latest")
            saved_seconds = state.get("clip_seconds", {name: gate[0] for name, gate in CLIP_GATES.items()})
            same_duration = stage == "full" or saved_seconds.get(stage) == self.clip_gates[stage][0]
            same_gate = same_duration and saved_intervals[stage] == self.intervals[stage]
            if latest is not None and stage in REFERENCE_VELOCITY_CLIP_STAGES:
                same_gate = (same_gate and latest.get("acceptance_scope") == REFERENCE_VELOCITY_ACCEPTANCE_SCOPE
                             and latest.get("strict_required_fraction") == self.strict_fractions.get(stage)
                             and latest.get("required_fraction") == self.clip_gates[stage][1])
            if latest is not None and (latest.get("stage") != stage or same_gate):
                self.latest = dict(latest)
                if latest.get("stage") == stage and stage in CLIP_PATIENCE_BY_STAGE:
                    self.latest["required_streak"] = CLIP_PATIENCE_BY_STAGE[stage]

    def next_probe(self, completed):
        """Return the next cumulative check for the current stage."""
        stage = self.stage
        if self.probe_anchors[stage] is None:
            self.probe_anchors[stage] = completed
        interval = self.intervals[stage]
        elapsed = completed - self.probe_anchors[stage]
        return completed + interval - elapsed % interval

    def start_long_course(self, completed):
        """Manual handoff without crediting the short-stage validation streak."""
        if self.stage != "short":
            raise ValueError("Manual long-course handoff requires a short-stage checkpoint")
        self.transitions.append(dict(iteration=completed, from_stage="short",
                                     to_stage="long", reason="manual"))
        self.progress = STAGE_STARTS["long"]
        self.stage = "long"
        self.probe_anchors["long"] = completed
        self.latest = None

    def start_full_course(self, completed):
        """Record a manual handoff at the restored checkpoint."""
        if self.stage == "full":
            return
        self.transitions.append(dict(iteration=completed, from_stage=self.stage,
                                     to_stage="full", reason="manual"))
        self.progress = STAGE_STARTS["full"]
        self.stage = "full"
        self.probe_anchors["full"] = completed

    def recheck_short_history(self, saved, history, completed, seed):
        """Use the latest matching short probes and anchor the handoff at the restored checkpoint."""
        short_seconds = self.clip_gates["short"][0]
        interval = self.intervals["short"]
        saved = saved or {}
        latest = saved.get("latest") or {}
        last = latest.get("iteration")
        if (self.stage != "short" or saved.get("version") != 1 or latest.get("stage") != "short"
                or saved.get("interval") != interval or saved.get("clip_seconds", {}).get("short") != short_seconds
                or not isinstance(last, int) or last <= 0 or last % interval or not 0 <= completed - last < interval):
            raise ValueError("Rechecking needs recent short validations from the same clip length and schedule")

        required = CLIP_PATIENCE_BY_STAGE["short"]
        rounds = list(range(last - (required - 1) * interval, last + 1, interval))
        episode_seconds = min(short_seconds, self.reference_seconds) if self.reference_seconds is not None else short_seconds
        records = [record for record in history
                   if record.get("stage") == "short" and record.get("iteration", -1) + 1 in rounds]
        if ([record["iteration"] + 1 for record in records] != rounds or any(
                record.get("seed") != seed or record.get("episode_seconds") != episode_seconds for record in records)):
            raise ValueError("Rechecking needs two consecutive formal short validations for this seed and clip length")

        self.latest = None
        for iteration, record in zip(rounds, records):
            self.check_clips(iteration, record, transition_at=completed)
        if self.stage == "short":
            raise ValueError("Saved short validations do not meet both active gates twice in a row")
        return rounds

    def check_clips(self, iteration, record, *, transition_at=None):
        stage = self.stage
        _, required_fraction, next_stage = self.clip_gates[stage]
        required_streak = CLIP_PATIENCE_BY_STAGE[stage]
        latest = self.latest or {}
        previous_iteration = latest.get("iteration")
        if previous_iteration is not None and iteration <= previous_iteration:
            raise ValueError("Curriculum checks must advance iteration counts")
        tested = record["tested"]
        qualified = record["quality_completed"]
        if record["kind"] != "coverage" or not 0 <= qualified <= record["completed"] <= tested:
            raise ValueError("Invalid curriculum clip validation record")
        if record.get("acceptance_scope") != REFERENCE_VELOCITY_ACCEPTANCE_SCOPE:
            raise ValueError("Clip gates require the reference-velocity validation result")
        fraction = qualified / tested if tested else 0.0
        passed = tested > 0 and fraction >= required_fraction
        strict_required = self.strict_fractions.get(stage)
        strict_qualified = record.get("acceptance_completed")
        if strict_required is not None:
            if strict_qualified is None or not 0 <= strict_qualified <= qualified:
                raise ValueError("Invalid strict clip pass count")
            passed = passed and strict_qualified / tested >= strict_required
        contiguous = latest.get("stage") == stage and previous_iteration == iteration - self.intervals[stage]
        previous_streak = latest["streak"] if contiguous else 0
        streak = min(required_streak, previous_streak + 1) if passed else 0
        self.latest = dict(iteration=iteration, stage=stage, tested=tested, qualified=qualified,
                           required_fraction=required_fraction, passed=passed, streak=streak,
                           required_streak=required_streak, acceptance_scope=record["acceptance_scope"])
        if strict_required is not None:
            self.latest.update(strict_qualified=strict_qualified, strict_required_fraction=strict_required)
        if stage == "short":
            # Fade the early jump exploration aid as short-clip tracking improves.
            self.progress = max(self.progress, 0.5 * min(1.0, fraction / SHORT_TRACKING_PROGRESS_TARGET))
        if streak >= required_streak:
            handoff = iteration if transition_at is None else transition_at
            self.transitions.append(dict(iteration=handoff, from_stage=stage, to_stage=next_stage))
            self.progress = STAGE_STARTS[next_stage]
            self.stage = next_stage
            self.probe_anchors[next_stage] = handoff

    def state_dict(self):
        return dict(version=1, interval=self.intervals["short"], long_interval=self.intervals["long"],
                    extended_interval=self.intervals.get("extended"), full_interval=self.intervals["full"],
                    long_probe_anchor=self.probe_anchors["long"],
                    extended_probe_anchor=self.probe_anchors.get("extended"), full_probe_anchor=self.probe_anchors["full"],
                    clip_seconds={stage: gate[0] for stage, gate in self.clip_gates.items()},
                    strict_clip_fractions=self.strict_fractions.copy(),
                    strict_clip_defaults=DEFAULT_STRICT_CLIP_FRACTIONS.copy(),
                    progress=self.progress, stage=self.stage,
                    latest=self.latest, transitions=list(self.transitions))
