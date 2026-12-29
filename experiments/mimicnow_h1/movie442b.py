"""Silent U4.4.2b matched-origin comparison. --check validates CPU inputs and labels without opening Kit."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

import render44 as renderer
from render44 import ROOT, MEDIA, digest, read, save, require


HERE = Path(__file__).resolve().parent
RUN = ROOT / "output/mimicnow_h1/U442b"
REVIEW = RUN / "review"
OUT = RUN / "render"
MOVIE = MEDIA / "Anon_H1_U442b.mp4"
TAGS = ("CL", "pilot", "full")
KEYS = ("A01", "R09", "A17", "R01")
HOLD = 60


def measured(path, row, stats, movie, raw, index, order):
    """Use the first replica only; never average poses or substitute successful takes."""
    n, planned = row["steps"], row["planned"]
    require(digest(path) == movie["sha256"] == row["sha256"] and movie["origin_index"] == index,
            f"{path} failed archive or origin verification")
    require(0 < n == stats["durations"][0] == movie["steps"] <= planned == stats["planned"]
            and planned > HOLD and row["passed"] == stats["first"] == (not row["fail"])
            and row["fail"] == stats["reasons"][0] and stats["terminated"][0] == ("termination" in row["fail"])
            and (n == planned or stats["terminated"][0]), f"{path} outcome or duration mismatch")
    with np.load(path, allow_pickle=False) as z:
        names = z["names"].tolist()
        if not order:
            order.extend(names)
        require(len(names) == len(set(names)) == 35 and set(names) == set(order) and "pelvis" in names,
                f"{path} link names")
        arrays = {k: z[k] for k in ("poses", "q", "xy", "force", "height", "origin")}
    for key, shape in (("poses", (n, 35, 7)), ("xy", (n,)), ("q", (n,)), ("force", (n, 2)),
                       ("height", (n,)), ("origin", (3,))):
        require(arrays[key].shape == shape and np.isfinite(arrays[key]).all(), f"{path} invalid {key}")
    arrays["poses"] = arrays["poses"][:, [names.index(k) for k in order]].astype(np.float64)
    require(np.allclose(np.linalg.norm(arrays["poses"][:, :, 3:], axis=-1), 1, atol=2e-4, rtol=0),
            f"{path} invalid quaternion")
    require(np.array_equal(arrays["origin"], raw["origins"][index])
            and np.allclose(arrays["height"], raw["states"][1:n+1, index, 2], atol=1e-6, rtol=0)
            and np.allclose(arrays["q"], raw["qerr"][:n, index], atol=4e-5, rtol=1e-6),
            f"{path} does not match first replica")
    for key, metric in (("q", "q_deg"), ("xy", "xy_m")):
        require(np.isclose(arrays[key].mean(dtype=float), row[metric], atol=1e-6, rtol=0)
                and np.isclose(stats[metric][0], row[metric], atol=1e-6, rtol=0),
                f"{path} {metric} mismatch")
    return dict(row=row, **arrays)


def prepare():
    plan_sha, audit_sha = digest(REVIEW / "plan.json"), digest(REVIEW / "audit.json")
    plan, audit = read(REVIEW / "plan.json"), read(REVIEW / "audit.json")
    require(audit["verified"] and plan_sha == audit["plan"] and audit["training"] == plan["training"]
            and audit["target"] == plan["target"] == "full"
            and digest(RUN / "locked.json") == audit["lock_sha256"] == plan["selection"],
            "Unverified review or changed selection")
    require(tuple(plan["layouts"]["capacity"]) == TAGS and set(KEYS).issubset(plan["clips"])
            and plan["physics_hz"] == 120 and plan["control_hz"] == 30
            and audit["repetitions"] == plan["repetitions"] == 16, "Unexpected review protocol")
    training = {tag: plan["training"][tag] for tag in TAGS}
    old, pilot, full = (training[k] for k in TAGS)
    require(all(m["method"] == "C" and m["size"] == "L" and m["step"] == 36 and m["lr"] > 0
                and m["step_size"] == m["n"]*24 for m in training.values())
            and old["n"] == pilot["n"] < full["n"] and old["lr"] != pilot["lr"] == full["lr"],
            "Unexpected initial learning rates, policy family or batch sizes")
    proof = dict(script=digest(Path(__file__)), renderer=digest(Path(renderer.__file__)),
                 overlay=digest(HERE / "video44.py"), review=audit_sha, plan=plan_sha, lock=plan["selection"],
                 columns=TAGS, training=training, sources={}, replica=0, physics_hz=120, control_hz=30,
                 hold_steps=HOLD, criteria="Single paired take; force > 5 N for foot indicators.")
    names, takes = [], {key: {} for key in KEYS}
    for tag in TAGS:
        folder, record, run = REVIEW / tag, plan["files"][tag], audit["runs"][tag]
        require(digest(folder / "summary.json") == run["summary"], tag+" changed summary")
        summary = read(folder / "summary.json")
        require(digest(Path(record["file"])) == record["sha256"] == run["checkpoint"] == summary["model"]
                and digest(folder / "raw.npz") == run["raw"] == summary["raw"], tag+" weights or raw data")
        require(list(summary["items"]) == list(audit["references"]), tag+" reference order")
        proof["sources"][tag] = dict(checkpoint=run["checkpoint"], summary=run["summary"], raw=run["raw"], items={})
        with np.load(folder / "raw.npz", allow_pickle=False) as z:
            raw = {k: z[k] for k in ("origins", "states", "qerr")}
        for key in KEYS:
            index = list(summary["items"]).index(key)
            item, row = summary["items"][key], plan["items"][tag][key]
            stats, movie, ref = run["items"][key], run["movies"][key], audit["references"][key]
            require(row == item["movie"] and ref["name"] == item["name"] == plan["names"][key]
                    and ref["steps"] + HOLD == row["planned"] == item["planned"]
                    and item["at_origin"] == stats["first"] == bool(item["outcomes"][0])
                    and row["steps"] == item["durations"][0] and item["reps"] == 16, tag+" "+key+" inconsistent take")
            take = measured(folder / (key+".npz"), row, stats, movie, raw, index, names)
            takes[key][tag] = take
            require(np.array_equal(take["origin"], takes[key][TAGS[0]]["origin"]), key+" unmatched origins")
            proof["sources"][tag]["items"][key] = dict(**row, origin_index=index, origin=take["origin"].tolist(),
                hold_measured=max(0, row["steps"]-ref["steps"]), frozen_frames=row["planned"]-row["steps"])
        print("CHECK", tag, training[tag]["lr"], training[tag]["n"],
              [(k, takes[k][tag]["row"]["steps"], takes[k][tag]["row"]["fail"]) for k in KEYS], flush=True)
    camera, pans = renderer.camera_paths(names, takes)
    proof["camera"] = camera
    require(digest(REVIEW / "plan.json") == plan_sha and digest(REVIEW / "audit.json") == audit_sha,
            "Review changed during preflight")
    return proof, plan["names"], takes, dict(camera, names=names), pans


def title(key, name, rows, training):
    from PIL import Image, ImageDraw
    from video44 import CUTS, COLORS, fit, verdict
    screen = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(screen)
    fit(d, (20, 24), 460, f"{key}    {name}", 23)
    fit(d, (1260, 24), 403, "U4.4.2b   ·   同位置首次实测   /   初始学习率与并行数", 17, "#c7d6eb", "rm", False)
    labels = ("U4.4 L", "学习率对照", "大并行默认")
    for i, t in enumerate(rows):
        a, b = CUTS[i:i+2]
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        d.rectangle((a, 83, b-1, 85), fill=COLORS[i])
        m = training[TAGS[i]]
        line = f"{labels[i]}    {m['lr']:.6f}    {m['n']:,} 并行"
        fit(d, (a+16, 64), b-a-119, line, 18, COLORS[i])
        row = t["row"]
        fit(d, (b-18, 64), 92, verdict(row), 18, "#8bf1cc" if row["passed"] else "#ffad9b", "rm")
        d.rectangle((a+16, 626, b-16, 631), fill="#36465e")
        line = round(a+16+(b-a-32)*(row["planned"]-HOLD)/row["planned"])
        d.line((line, 623, line, 634), fill="#fdf7de", width=2)
    return screen


def record(app, prepared):
    from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb
    from video44 import CUTS, FF, overlay, verify_movie

    proof, names, takes, camera, pans = prepared
    publish, viewport = renderer.scene(camera)
    tmp = OUT / "pending.mp4"
    stream = hashlib.sha256()
    samples, timeline, count, captures = [], [], 0, 0
    with subprocess.Popen([FF, "-v", "error", "-n", "-f", "rawvideo", "-s", "1280x720", "-pix_fmt", "rgb24",
                           "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "5",
                           "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(tmp)], stdin=subprocess.PIPE) as proc:
        for key in KEYS:
            rows = [takes[key][tag] for tag in TAGS]
            poses = [t["display"] for t in rows]
            real = list(map(len, poses))
            shown = [None]*3
            planned = rows[0]["row"]["planned"]
            base = title(key, names[key], rows, proof["training"])
            timeline.append(dict(key=key, name=names[key], start=count, frames=planned, real=real))
            samples.extend([count, count+min(planned-2, min(real), planned-HOLD), count+planned-1])
            for i in range(planned):
                if i < max(real):
                    publish(i, poses, pans[key][i])
                    for _ in range(35 if not captures else 5 if i == 0 else 1):
                        app.update()
                    if not captures:
                        viewport.camera_path = "/World/Camera"
                        app.update()
                    for _ in range(8):
                        rgb = _capture_viewport_rgb()
                        if rgb is not None and rgb.shape == (720, 1280, 3):
                            break
                        app.update()
                    else:
                        raise RuntimeError("Invalid viewport")
                    captures += 1
                    for j, n in enumerate(real):
                        if i < n:
                            shown[j] = rgb[86:615, CUTS[j]:CUTS[j+1]].copy()
                raw = overlay(base, shown, i+1, rows, planned).tobytes()
                stream.update(raw)
                proc.stdin.write(raw)
                count += 1
            print("RENDER", key, real, count, flush=True)
    require(proc.returncode == 0 and count == sum(c["frames"] for c in timeline)
            and captures == sum(max(c["real"]) for c in timeline), "Render or encoding failed")
    sheets = verify_movie(tmp, count, samples, OUT, "comparison")
    require(digest(REVIEW / "plan.json") == proof["plan"] and digest(REVIEW / "audit.json") == proof["review"],
            "Changed review during recording")
    proof.update(frames=count, captures=captures, resolution=[1280, 720], fps=30, audio=False,
                 timeline=timeline, raw_rgb_sha256=stream.hexdigest(), sheets=sheets, samples=samples,
                 file=str(MOVIE), sha256=digest(tmp))
    MOVIE.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(MOVIE)
    save(OUT / "audit.json", proof)
    print("VERIFIED", count, MOVIE, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    prepared = prepare()
    if check:
        from video44 import CUTS, overlay
        proof, names, takes, _, _ = prepared
        blank = [np.zeros((529, b-a, 3), dtype=np.uint8) for a, b in zip(CUTS, CUTS[1:])]
        for key in KEYS:
            rows = [takes[key][tag] for tag in TAGS]
            base = title(key, names[key], rows, proof["training"])
            planned = rows[0]["row"]["planned"]
            for step in {1, planned-HOLD, planned, *(len(t["q"]) for t in rows)}:
                require(overlay(base, blank, step, rows, planned).size == (1280, 720), "Bad frame size")
        print("CPU ONLY OK", sum(takes[k][TAGS[0]]["row"]["planned"] for k in KEYS), "frames", flush=True)
        return
    require(not MOVIE.exists(), "Refusing to overwrite an existing U4.4.2b video")
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "pid.txt").write_text(str(os.getpid()), encoding="ascii")
    sys.path[:0] = [str(ROOT), str(ROOT / "source/pmx_prototype")]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1280, "height": 720, "renderer": "RaytracedLighting",
                         "anti_aliasing": 1, "extra_args": ["--/app/asyncRendering=false"]})
    code = 1
    try:
        record(app, prepared)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
