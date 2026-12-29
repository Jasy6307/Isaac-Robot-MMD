"""Verify U4.1 traces and videos. With no split argument, also build the combined player."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

import u41_view as viewer
from night import RUNS, find_ffmpeg
from src.motion_library import MotionLibrary, digest
from src.spec import convert
from u41_view import read_json, require


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def source_check(root, key, row):
    cmu = key[0] in "CD"
    folder = root / ("CMU" if cmu else "STYLE")
    original = row["original"]
    raw = folder / original.get("download_dir", "") / row["source"]
    if cmu:
        raw = raw.with_suffix(".bvh")
    require(digest(raw) == original["sha256"], f"{key} source mismatch")
    require(digest(folder / (key + ".npz")) == row["input_hash"], f"{key} normalized input mismatch")


def verify_trace(run, refs, bank, key, m):
    x, contact = bank.get(key)
    n = m["steps"]
    with np.load(refs / (key + ".npz")) as ref, np.load(run / (key + ".npz")) as data:
        require(len(x) == m["planned"] + 1 and np.array_equal(x, ref["x"])
                and np.array_equal(contact, ref["contact"]), f"{key} reference library mismatch")
        a, b = ref["names"].tolist(), data["names"].tolist()
        require(len(a) == len(b) == len(set(b)) == 35 and set(a) == set(b), f"{key} link names")
        target, actual = ref["poses"], data["poses"]
        for poses, length in ((target, len(x)), (actual, n)):
            require(poses.shape == (length, len(a), 7) and np.isfinite(poses).all()
                    and np.allclose(np.linalg.norm(poses[:, :, 3:], axis=-1), 1, atol=1e-4),
                    f"{key} invalid poses")
        require(np.allclose(convert(torch.as_tensor(target[:, :, :3])).numpy(), ref["bones"], atol=1e-5),
                f"{key} reference skeleton and video target disagree")
    tr = torch.load(run / (key + ".pt"), weights_only=True, map_location="cpu")
    require(len(tr["s"]) == len(tr["s1"]) == len(tr["term"]) == n
            and torch.equal(tr["s1"][:-1], tr["s"][1:])
            and torch.isfinite(tr["s"]).all() and torch.isfinite(tr["s1"]).all()
            and not tr["term"][:-1].any() and bool(tr["term"][-1]) == m["terminated"],
            f"{key} discontinuous or invalid rollout")
    s = tr["s1"][:, 0].numpy()
    pelvis = convert(torch.as_tensor(actual[:, b.index("pelvis"), :3])).numpy()
    require(np.allclose(pelvis, s[:, :3], atol=1e-5), f"{key} measured poses disagree with rollout")
    d = np.linalg.norm(s[:, :2] - x[1:n+1, :2], axis=-1)
    q = np.rad2deg(abs(s[:, 13:44] - x[1:n+1, 18:49]))
    active = m["active_steps"]
    check = dict(q_deg=q.mean(), xy_m=d.mean(), p95_m=np.quantile(d, .95),
                 active_q_deg=q[:active].mean(), active_xy_m=d[:active].mean(),
                 last_z=s[-1, 2], min_z=s[:, 2].min())
    for name, value in check.items():
        require(np.isclose(value, m[name], atol=1e-6), f"{key} incorrect {name}")
    # Independently apply the unchanged U4.0 tracking and final hold thresholds.
    failures = []
    if m["terminated"] or n != len(x) - 1:
        failures.append("termination")
    if q.mean() > 10 or d.mean() > .15 or np.quantile(d, .95) > .30:
        failures.append("tracking")
    if not m["terminated"]:
        speed = np.linalg.norm(s[-60:, 7:9], axis=-1).mean()
        if speed > .05 or d[-1] > .05:
            failures.append("finish")
    require(m["passed"] == (not failures) and m["fail"] == failures, f"{key} verdict mismatch")
    return dict(poses=digest(run / (key + ".npz")), trace=digest(run / (key + ".pt")))


def verify_movie(video, count, samples, run, split):
    # Decode each presentation frame once, including the held tail after early termination.
    # Each contact sheet shows up to five motions, with three samples per row.
    expr = "+".join(f"eq(n,{i})" for i in samples)
    pattern = run / f"{split}_%02d.jpg"
    proc = subprocess.run([
        find_ffmpeg(), "-y", "-hide_banner", "-xerror", "-nostats", "-i", str(video), "-map", "0:v:0",
        "-vf", f"showinfo=checksum=0,select='{expr}',scale=384:216,tile=3x5",
        "-fps_mode", "passthrough", "-q:v", "3", str(pattern)
    ], capture_output=True)
    log = proc.stderr.decode(errors="replace")
    require(proc.returncode == 0, log[-2500:])
    stream = log.split("Stream mapping:")[0]
    require(re.search(r"Video:.*1280x720.*\b30 fps", stream), f"{video} expected 720p30")
    clock = re.search(r"config in time_base: (\d+)/(\d+), frame_rate: 30/1\b", log)
    require(clock, f"{video} missing 30 Hz timing")
    num, den = map(int, clock.groups())
    frames = re.findall(r"\] n:\s*(\d+) pts:\s*(-?\d+) pts_time:\S+\s+duration:\s*(\d+)", log)
    require(len(frames) == count, f"{video} decoded {len(frames)} / {count} frames")
    for i, (index, timestamp, length) in enumerate(frames):
        require(int(index) == i and int(timestamp) * num * 30 == i * den
                and int(length) * num * 30 == den, f"{video} invalid frame timing at {i}")
    sheets = [run / f"{split}_{i+1:02d}.jpg" for i in range((len(samples) + 14) // 15)]
    require(all(f.stat().st_size for f in sheets), f"{video} missing sample sheet")
    return [f.name for f in sheets]


def verify(args, result, split):
    refs, rows, clips = viewer.read_split(args, result, split)
    bank = MotionLibrary(refs / "library")
    require(set(bank.clips) == set(rows), f"{split} library IDs")
    source = args.source if split == "dev" else args.blind_source
    video = args.out.parent / clips[0]["trial"]["video"]
    metrics = result["metrics"]
    timeline = args.run / (video.stem + "_timeline.json")
    keys = [c["id"] for c in clips]
    require(read_json(timeline) == [metrics[k] for k in keys], f"{split} timeline mismatch")
    samples, traces = [], {}
    for k in keys:
        m = metrics[k]
        source_check(source, k, rows[k])
        traces[k] = verify_trace(args.run, refs, bank, k, m)
        # Capture the early motion, last measured or active pose, and last frame of the hold.
        last = m["steps"] if m["terminated"] else m["active_steps"]
        middle = max(1, min(last - 1, m["planned"] - 2))
        samples.extend(m["video_start"] + i for i in (min(16, middle // 2), middle, m["planned"] - 1))
    count = sum(metrics[k]["planned"] for k in keys)
    sheets = verify_movie(video, count, samples, args.run, split)
    report = dict(name=video.name, sha256=digest(video), checkpoint_sha256=result["sha256"],
                  manifest_sha256=digest(refs / "manifest.json"), timeline_sha256=digest(timeline),
                  frames=count, fps=30, measured=sum(metrics[k]["steps"] for k in keys),
                  passed=[k for k in keys if metrics[k]["passed"]],
                  completed=[k for k in keys if not metrics[k]["terminated"]],
                  terminated=[k for k in keys if metrics[k]["terminated"]],
                  samples=samples, sheets=sheets, traces=traces)
    if split == "dev":
        report["u3_result_sha256"] = digest(args.old_run / "result.json")
        report["u3_passed"] = [c["id"] for c in clips if c["u3"]["passed"]]
        report["comparison"] = {name: [c["id"] for c in clips if c["change"] == name]
                                for name in ("fixed", "retained", "regressed", "unresolved", "changed")}
        report["changed_now_passed"] = [c["id"] for c in clips if c["now_passed"] and not c["same_reference"]]
    if "u3_same" in clips[0]:
        report["controls_sha256"] = digest(args.run / "controls.json")
        report["u3_same_passed"] = [c["id"] for c in clips if c["u3_same"]["passed"]]
        report["comparison_same_reference"] = {
            status: [c["id"] for c in clips if c["control_change"] == status]
            for status in ("fixed", "retained", "regressed", "unresolved")}
    save(args.run / f"verified_{split}.json", report)
    print(split, "verified", count, "frames,", len(report["passed"]), "/", len(keys), "passed,", sheets)
    return report, clips


def main():
    parser = viewer.arguments()
    parser.description = __doc__
    parser.add_argument("split", choices=tuple(viewer.SPLITS), nargs="?")
    parser.add_argument("--source", type=Path, default=RUNS / "U4source")
    parser.add_argument("--blind-source", type=Path, default=RUNS / "U41source")
    args = parser.parse_args()
    result = viewer.evaluate_files(args.run)
    reports, clips = {}, []
    for split in ([args.split] if args.split else viewer.SPLITS):
        reports[split], group = verify(args, result, split)
        clips.extend(group)
    if not args.split:
        require(len(clips) == len(result["metrics"]), "Unexpected trial IDs")
        viewer.build(args, clips)
        save(args.run / "verified.json", dict(checkpoint=result["checkpoint"], sha256=result["sha256"],
             result_sha256=digest(args.run / "result.json"), viewer_sha256=digest(args.out), videos=reports))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
