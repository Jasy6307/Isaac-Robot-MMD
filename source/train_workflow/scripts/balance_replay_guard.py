"""Use matched policy replays to propose conservative balance-window rollbacks."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from source.train_workflow.utils.grounding.motion import read_motion, sha256, write_motion


def tracking(reference, replay):
    """Tilt in radians, horizontal distance in metres, mean squared hip error."""
    n = len(reference.q)
    if replay.fps != reference.fps or len(replay.q) < n:
        raise ValueError("Use complete rollouts on the same clock")
    hips = [name for name in reference.names if "_hip_" in name]
    if len(hips) != 6:
        raise ValueError("Expected six hip axes")
    diff = (replay.q[:n, [replay.names.index(k) for k in hips]]
            - reference.q[:, [reference.names.index(k) for k in hips]])
    tilt = np.arccos(np.clip((replay.root_rot[:n,:,2]*reference.root_rot[:,:,2]).sum(1), -1, 1))
    xy = np.linalg.norm(replay.root_pos[:n,:2]-reference.root_pos[:,:2], axis=1)
    return np.column_stack((tilt, xy, np.mean(diff**2, axis=1)))


def decisions(windows, original, candidate):
    """Keep tradeoffs for review. Reverse changes when every axis degraded."""
    selected = [w for w in windows if w["selected"]]
    for w, following in zip(selected, selected[1:]+[dict(start=len(original))]):
        start, end = w["start"], w["end"]
        stop = following["start"]
        if not 0 <= start < end <= stop <= len(original):
            raise ValueError("Invalid or overlapping correction windows")
        before = original[start:stop].mean(0)
        after = candidate[start:stop].mean(0)
        yield dict(start=start, end=end, evaluated_until=stop,
                   before=before.tolist(), after=after.tolist(), rollback=bool(np.all(after > before)))


def propose(report, baseline, trial, output):
    data = json.loads(report.read_text(encoding="utf8"))
    motions = []
    keys = []
    for key, path in (("before", baseline), ("after", trial)):
        info = data[key]
        m = read_motion(info["path"])
        if sha256(m.path) != info["sha256"]:
            raise ValueError("Reference hash mismatch")
        with h5py.File(path) as f:
            if Path(f.attrs["source_reference_h5"]).resolve() != m.path:
                raise ValueError("Wrong replay reference")
            keys.append((str(f.attrs["policy_checkpoint"]), int(f.attrs["rollout_seed"])))
        motions.append(m)
    if keys[0] != keys[1] or keys[0][1] < 0:
        raise ValueError("Matched checkpoint and explicit seed required")
    old, new = motions
    if (old.names != new.names or old.fps != new.fps or old.q.shape != new.q.shape
            or not np.array_equal(old.baseline,new.baseline)):
        raise ValueError("Mismatched motion layouts")
    rows = list(decisions(data["windows"], tracking(old,read_motion(baseline)),
                          tracking(new,read_motion(trial))))
    output.mkdir(parents=True,exist_ok=False)
    dest = output/"balance_candidate.h5"
    write_motion(new,dest,new.delta,attributes=dict(staging_only=True,body_collision_validated=False,
                 training_h5_ready=False,balance_passed=False))
    with h5py.File(old.path) as src, h5py.File(dest,"r+") as dst:
        for k in ("record_root_anchor_pos","record_root_anchor_quat_wxyz"):
            np.testing.assert_array_equal(src.attrs[k],dst.attrs[k])
        for row in rows:
            if row["rollback"]:
                span = slice(row["start"], row["end"])
                for k in ("joint_pos_delta","root_pos_delta","root_quat_delta_wxyz"):
                    dst[k][span] = src[k][span]
        quat = dst["root_quat_delta_wxyz"][:]
        if np.any((quat[1:]*quat[:-1]).sum(1)<0):
            raise ValueError("Discontinuous quaternion seam")
    receipt = dict(checkpoint=keys[0][0], seed=keys[0][1], report=str(report.resolve()),
                   replay_sha256=[sha256(baseline),sha256(trial)], metrics=["tilt_rad","xy_m","hip_mse_rad2"],
                   windows=rows, sha256=sha256(dest), requires_revalidation=True)
    (output/"rollback.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["report","baseline","trial","output"]:
        p.add_argument("--"+arg,type=Path,required=True)
    print([r["start"] for r in propose(**vars(p.parse_args())) if r["rollback"]])
