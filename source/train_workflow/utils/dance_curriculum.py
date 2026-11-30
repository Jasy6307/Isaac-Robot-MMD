"""Readiness checks for the two local-clip stages of G1 dance training."""
from __future__ import annotations


STAGE_STARTS = {"short": 0.0, "long": 0.55, "full": 0.85}
CLIP_GATES = {"short": (3.0, 0.90, "long"), "long": (12.0, 0.95, "full")}
CLIP_PATIENCE = 2


def curriculum_stage(progress):
    if not 0 <= progress <= 1:
        raise ValueError("Progress must be in [0,1]")
    return "short" if progress < STAGE_STARTS["long"] else "long" if progress < STAGE_STARTS["full"] else "full"


class AdaptiveCurriculum:
    def __init__(self, progress, interval, state=None):
        if interval < 1:
            raise ValueError("Adaptive curriculum requires a positive validation interval")
        self.progress = float(progress)
        self.interval = int(interval)
        self.latest = None
        self.transitions = []
        if state and state.get("version") == 1:
            self.transitions = list(state.get("transitions", []))
            if state.get("interval") == self.interval:
                self.latest = state.get("latest")

    @property
    def stage(self):
        return curriculum_stage(self.progress)

    def check_clips(self, iteration, record):
        stage = self.stage
        _, required_fraction, next_stage = CLIP_GATES[stage]
        latest = self.latest or {}
        previous_iteration = latest.get("iteration")
        if previous_iteration is not None and iteration <= previous_iteration:
            raise ValueError("Curriculum checks must advance iteration counts")
        tested = record["tested"]
        qualified = record["quality_completed"]
        if record["kind"] != "coverage" or not 0 <= qualified <= record["completed"] <= tested:
            raise ValueError("Invalid curriculum clip validation record")
        fraction = qualified / tested if tested else 0.0
        passed = tested > 0 and fraction >= required_fraction
        contiguous = latest.get("stage") == stage and previous_iteration == iteration - self.interval
        streak = (latest["streak"] if contiguous else 0) + 1 if passed else 0
        self.latest = dict(iteration=iteration, stage=stage, tested=tested, qualified=qualified,
                           required_fraction=required_fraction, passed=passed, streak=streak,
                           required_streak=CLIP_PATIENCE)
        if stage == "short":
            # Fade the early jump exploration aid as short-clip tracking improves.
            self.progress = max(self.progress, 0.5 * min(1.0, fraction / required_fraction))
        if streak >= CLIP_PATIENCE:
            self.transitions.append(dict(iteration=iteration, from_stage=stage, to_stage=next_stage))
            self.progress = STAGE_STARTS[next_stage]

    def state_dict(self):
        return dict(version=1, interval=self.interval, progress=self.progress, stage=self.stage,
                    latest=self.latest, transitions=list(self.transitions))
