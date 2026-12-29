"""Audit U4.3 videos, their PhysX traces and the paired U4.2 baseline. Omit split to build HTML."""
from pathlib import Path

import numpy as np
import torch

import u43_view as viewer
from night import RUNS
from src.motion_library import MotionLibrary, digest, geometry
from u41_report import save, verify_movie, verify_trace
from u43_view import read_json, require


def check_source(args, key, row):
    root = args.source if key[0] in "CS" else args.previous_source if key[0] in "DN" else args.u42_source if key[0] in "EP" else args.extra_source if key[0] in "AB" else args.blind_source
    cmu = key[0] in "CDEAH"
    folder = root / ("CMU" if cmu else "STYLE")
    original = row["original"]
    raw = folder / original.get("download_dir", "") / row["source"]
    if cmu:
        raw = raw.with_suffix(".bvh")
    require(digest(raw) == original["sha256"], f"{key} source mismatch")
    require(digest(folder / (key + ".npz")) == row["input_hash"], f"{key} normalized input mismatch")


def check_feet(path, row, x, target):
    """Reconstruct supplemental diagnostics from raw foot corners, impulses and root velocity."""
    trace = torch.load(path, weights_only=True, map_location="cpu")
    n = row["steps"]
    a = min(row["active_steps"], n)
    pos = trace["sole"][:, 0].numpy()
    force = trace["contact"][:, 0, :, :, 2].mean(1).numpy()
    velocity = trace["s1"][:, 0, 7:9].numpy()
    require(pos.shape == (n, 2, 4, 3) and force.shape == (n, 2)
            and target.shape == (row["active_steps"] + 1, 2, 4, 3)
            and all(np.isfinite(v).all() for v in (target, pos, force)), f"{path} foot trace")
    planted = (force > 5)[:, :, None] & (pos[..., 2] < .01)
    deltas = np.diff(pos[..., :2], axis=0)[planted[1:] & planted[:-1]]
    slip = np.linalg.norm(deltas, axis=1) * 30
    swing = np.min(target[1:a+1, ..., 2], axis=2) > .03
    clear = (np.min(pos[:a, ..., 2], axis=2) > .015) & (force[:a] < 5)
    speed = np.linalg.norm(x[:, 12:14], axis=1)
    braking = np.flatnonzero(speed[:-6] - speed[6:] >= .20) + 6
    measured = braking[braking <= n]
    error = np.linalg.norm(velocity[measured-1] - x[measured, 12:14], axis=1)
    stats = dict(close_contact_mps=float(slip.mean()) if len(slip) else None,
                 target_clear_foot_frames=int(swing.sum()), actual_clear_in_swing=int((swing & clear).sum()),
                 brake_mps=float(error.mean()) if len(error) else None, brake_frames=len(error),
                 brake_total=len(braking), brake_sum=float(error.sum()), slip_samples=len(slip),
                 slip_sum=float(slip.sum()))
    for name, value in stats.items():
        if name not in row and name not in viewer.DIAGNOSTICS:
            continue
        reported = row[name]
        ok = reported == value
        if isinstance(value, float) and reported is not None:
            ok = np.isclose(reported, value, rtol=1e-5, atol=1e-7)
        require(ok, f"{path} inconsistent {name}, got {reported}, expected {value}")
    return stats


def aggregate(items):
    """Use sample and foot-frame totals, never treat a missing interval as zero speed."""
    def total(key):
        return sum(row[key] for row in items)

    def ratio(num, den):
        return total(num) / total(den) if total(den) else None

    return dict(close_contact_mps=ratio("slip_sum", "slip_samples"), slip_samples=total("slip_samples"),
                target_clear_foot_frames=total("target_clear_foot_frames"),
                actual_clear_in_swing=total("actual_clear_in_swing"),
                clear_fraction=ratio("actual_clear_in_swing", "target_clear_foot_frames"),
                brake_mps=ratio("brake_sum", "brake_frames"), brake_frames=total("brake_frames"),
                brake_total=total("brake_total"))


def verify(args, pair, split):
    result, old = pair
    refs, rows, clips = viewer.read_split(args, pair, split)
    bank = MotionLibrary(refs / "library")
    require(set(bank.clips) == set(rows), f"{split} library IDs")
    video = args.out.parent / clips[0]["trial"]["video"]
    timeline = args.run / (video.stem + "_timeline.json")
    metrics = result["metrics"]
    keys = viewer.keys(split)
    require(read_json(timeline) == [metrics[k] for k in keys], f"{split} timeline mismatch")
    previous = viewer.evaluate_files(args.previous_run)
    require(previous["sha256"] == old["sha256"], "U4.2 baseline checkpoint mismatch")
    samples, traces = [], {}
    diagnostics = {"U4.3": [], "U4.2": []}
    for key in keys:
        m = metrics[key]
        check_source(args, key, rows[key])
        baseline = args.run / "baseline"
        x = bank.get(key)[0]
        # Use the actor's reference states for the 3 cm swing threshold, as in u43_eval.
        sole = geometry(x)[2][:m["active_steps"]+1]
        traces[key] = {}
        for version, folder, row in (("U4.3", args.run, m), ("U4.2", baseline, old["metrics"][key])):
            info = verify_trace(folder, refs, bank, key, row)
            stats = check_feet(folder / (key + ".pt"), row, x, sole)
            diagnostics[version].append(stats)
            traces[key][version] = dict(**info, feet=stats)
        last = m["steps"] if m["terminated"] else m["active_steps"]
        middle = max(1, min(last - 1, m["planned"] - 2))
        samples.extend(m["video_start"] + i for i in (min(16, middle // 2), middle, m["planned"] - 1))
    count = sum(metrics[k]["planned"] for k in keys)
    sheets = verify_movie(video, count, samples, args.run, split)
    report = dict(name=video.name, sha256=digest(video), checkpoint_sha256=result["sha256"],
                  baseline_checkpoint_sha256=old["sha256"], baseline_sha256=digest(args.run / "baseline.json"),
                  manifest_sha256=digest(refs / "manifest.json"), timeline_sha256=digest(timeline),
                  frames=count, fps=30, measured=sum(metrics[k]["steps"] for k in keys),
                  passed=[k for k in keys if metrics[k]["passed"]],
                  completed=[k for k in keys if not metrics[k]["terminated"]],
                  terminated=[k for k in keys if metrics[k]["terminated"]],
                  u42_same_passed=[c["id"] for c in clips if c["baseline"]["passed"]],
                  comparison_same_reference={
                      status: [c["id"] for c in clips if c["change"] == status]
                      for status in ("fixed", "retained", "regressed", "unresolved")},
                  feet={name: aggregate(values) for name, values in diagnostics.items()},
                  samples=samples, sheets=sheets, traces=traces)
    save(args.run / f"verified_{split}.json", report)
    print(split, "verified", count, "frames,", len(report["passed"]), "/", len(keys), "passed,", sheets)
    return report, clips


def main():
    parser = viewer.arguments()
    parser.description = __doc__
    parser.add_argument("split", choices=tuple(viewer.SPLITS), nargs="?")
    parser.add_argument("--source", type=Path, default=RUNS / "U4source")
    parser.add_argument("--previous-source", type=Path, default=RUNS / "U41source")
    parser.add_argument("--u42-source", type=Path, default=RUNS / "U42source")
    parser.add_argument("--extra-source", type=Path, default=RUNS / "U43source")
    parser.add_argument("--blind-source", type=Path, default=RUNS / "U43testsource")
    parser.add_argument("--previous-run", type=Path, default=RUNS / "U42eval")
    args = parser.parse_args()
    pair = viewer.evaluations(args.run)
    reports, clips = {}, []
    for split in ([args.split] if args.split else viewer.SPLITS):
        reports[split], group = verify(args, pair, split)
        clips.extend(group)
    if not args.split:
        viewer.build(args, clips)
        save(args.run / "verified.json", dict(checkpoint=pair[0]["checkpoint"], sha256=pair[0]["sha256"],
             result_sha256=digest(args.run / "result.json"), viewer_sha256=digest(args.out), videos=reports))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
