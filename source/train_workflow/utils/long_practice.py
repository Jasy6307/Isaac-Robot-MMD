"""Load a time-aligned pose guide for an isolated long-course trial."""

import json
import math
from pathlib import Path


def load_guide(path, report):
    guide = json.loads(Path(path).read_text(encoding="utf-8"))
    if guide["source_sha256"] != report["source_sha256"] or guide["control_hz"] != report["control_hz"]:
        raise ValueError("The practice guide must use the training reference and control clock")
    hz = guide["control_hz"]
    first = guide["start_step"]
    targets = guide["targets"]
    if not isinstance(first, int) or first < 0 or not targets or (first + len(targets)) / hz > report["duration_s"]:
        raise ValueError("Practice guide lies outside the reference")
    if any(len(row) != 2 or not all(math.isfinite(value) for value in row) for row in targets):
        raise ValueError("Expected finite ankle gap and knee angle pairs")
    lo, hi = guide["reset_seconds"]
    if not (0 <= lo < hi < first / hz and hi + 20 <= report["duration_s"] and
            lo + 20 >= (first + len(targets)) / hz):
        raise ValueError("Every practice episode must contain the complete guide")
    return guide
