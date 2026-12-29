"""Silent U4.4 dance regression, three measured columns, one Kit viewport. --check is CPU only."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

import render44 as renderer
from render44 import WORK, MEDIA, ROOT, digest, read, save, require


HERE = Path(__file__).resolve().parent
HISTORY = WORK.parent / "U432dance"
FIX = WORK.parent / "U43danceFix"
RUN = WORK / "dance"
OUT = WORK / "dance_render"
MOVIE = MEDIA / "Anon_H1_U44_dance.mp4"
TAGS = ("U43", "U432", "CS")
KEYS = ("D01", "D02", "D03", "D04")
RESULTS = "40df5fb2efc2c4bd59f3d975e16e0665fc2cab04363ba53e43630b336849bcf3"


def prepare():
    import torch
    from dance432_audit import Kinematics, load, score, validate_trace
    torch.set_num_threads(1)
    require(digest(RUN / "results.json") == RESULTS, "U4.4 result changed")
    result, plan = read(RUN / "results.json"), read(RUN / "plan.json")
    require(all(result[k] == v for k, v in plan.items()) and result["best"]["arm"] == "CS"
            and result["inference"] == "U432.bind with U44.actor" and result["order"] == list(KEYS)
            and result["mode"] == "main", "Wrong candidate, order or protection")
    require(digest(WORK / "size_choice.json") == result["size_choice_sha256"] and
            digest(HISTORY / "audit.json") == result["baseline_audit_sha256"], "Historical audit mismatch")
    for file, expected in result["files"].items():
        require(digest(HERE / file) == expected, file)
    old = read(HISTORY / "audit.json")
    runs = old["runs"]["main"]
    require(result["baseline"] == runs["U432"] and result["metrics"] == result["candidate"]["items"]
            and result["parent"] == runs["U432"]["checkpoint"], "Baseline mismatch")
    runs = dict(U43=runs["U43"], U432=runs["U432"], CS=result["candidate"])
    refs = FIX / "inputs"
    require(digest(refs / "manifest.json") == old["manifest"] == result["manifest"], "Reference manifest")
    meta, targets = read(refs / "manifest.json"), {}
    for key in KEYS:
        src = refs / (key+".npz")
        require(digest(src) == result["motion_hashes"][key] == meta[key]["hash"], key)
        with np.load(src) as f:
            x = targets[key] = f["x"]
        require(x.shape == (181, 80) and np.isfinite(x).all() and (x[121:] == x[121]).all()
                and (x[121, :12] == x[120, :12]).all() and (x[121, 18:49] == x[120, 18:49]).all(),
                key+" missing 60-step hold")
    fk = Kinematics(load())
    takes = {k: {} for k in KEYS}
    proof = dict(script=digest(Path(__file__)), results=RESULTS, history=result["baseline_audit_sha256"],
                 manifest=result["manifest"], motions=result["motion_hashes"], columns=TAGS, runs={},
                 renderer=digest(Path(renderer.__file__)), overlay=digest(HERE / "video44.py"))
    for tag, base in zip(TAGS, [FIX / "U43/main", HISTORY / "U432/main", RUN]):
        source = runs[tag]
        if tag != "CS":
            require(digest(base / "result.json") == source["result"], tag+" metadata")
            info = read(base / "result.json")
        else:
            info = result
        require(digest(Path(info["checkpoint"])) == source["checkpoint"] == info["sha256"] and
                info["manifest"] == result["manifest"] and info["mode"] == "main" and
                [info[k] for k in ("physics_hz", "control_hz", "active_steps", "hold_steps")] == [120, 30, 120, 60],
                tag+" protocol")
        require(digest(base / "actual.npz") == source["actual"], tag+" measured poses")
        with np.load(base / "actual.npz") as z:
            names = z["names"].tolist()
            require(len(names) == 35 and set(names) == set(fk.names), tag+" link names")
            actual = z["poses"][:, [names.index(n) for n in fk.names]]
        require(actual.shape == (source["steps"], 35, 7) and np.isfinite(actual).all(), tag+" pose count")
        items, start = {}, 0
        for key in KEYS:
            row, m = source["items"][key], info["metrics"][key]
            path = base / (key+".pt")
            require(digest(path) == row["sha256"] == m.get("trace", m.get("sha256")) and
                    row["start"] == m["start"] == start and row["ref_hash"] == result["motion_hashes"][key]
                    and (tag == "U43" or row["guard_active"]), tag+" "+key+" trace")
            tr = torch.load(path, map_location="cpu", weights_only=True)
            n, x = len(tr["s1"]), targets[key]
            poses = actual[start:start+n]
            geometry = validate_trace(path, x, tr, poses, fk)
            calc = score(x, tr)
            require(all(row[k] == v for k, v in calc.items()) and 0 < n <= 180 and
                    (calc["terminated"] or n == 180), tag+" "+key+" score")
            s = tr["s1"][:, 0].numpy()
            force = tr["contact"][:, 0, :, :, 2].mean(1).numpy()
            takes[key][tag] = dict(row=calc, poses=poses, force=force,
                xy=np.linalg.norm(s[:, :2] - x[1:n+1, :2], axis=1),
                q=np.abs(np.rad2deg(s[:, 13:44] - x[1:n+1, 18:49])).mean(1))
            items[key] = dict(**calc, start=start, sha256=row["sha256"], geometry=geometry,
                              active_measured=min(120,n), hold_measured=max(n-120,0), frozen_frames=180-n)
            start += n
        require(start == len(actual), tag+" unused poses")
        proof["runs"][tag] = dict(actual=source["actual"], checkpoint=source["checkpoint"], items=items)
        print("CHECK", tag, [(k, m["steps"], m["fail"]) for k, m in items.items()], flush=True)
    camera, pans = renderer.camera_paths(fk.names, takes)
    proof["camera"] = camera
    return proof, meta, takes, dict(camera, names=fk.names), pans


def title(key, name, rows):
    from PIL import Image, ImageDraw
    from video44 import CUTS, COLORS, fit, verdict
    screen = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(screen)
    fit(d, (20, 24), 460, f"{key}    {name}", 23)
    fit(d, (1260, 24), 403, "U4.4    /    舞蹈回归    ·    实测   120 / 30 Hz", 17, "#c7d6eb", "rm", False)
    labels = ("U4.3   原始策略", "U4.3.2   保护与补偿", "C / S   同版保护与补偿")
    for i, t in enumerate(rows):
        a, b = CUTS[i:i+2]
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        d.rectangle((a, 83, b-1, 85), fill=COLORS[i])
        fit(d, (a+18, 64), b-a-133, labels[i], 19, COLORS[i])
        row = t["row"]
        fit(d, (b-18, 64), 92, verdict(row), 18, "#8bf1cc" if row["passed"] else "#ffad9b", "rm")
        d.rectangle((a+16, 626, b-16, 631), fill="#36465e")
        line = round(a+16+(b-a-32)*2/3)
        d.line((line, 623, line, 634), fill="#fdf7de", width=2)
    return screen


def record(app, prepared):
    from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb
    from video44 import CUTS, FF, overlay, verify_movie

    proof, meta, takes, camera, pans = prepared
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
            base = title(key, meta[key]["name"], rows)
            timeline.append(dict(key=key, name=meta[key]["name"], start=count, frames=180, real=real))
            samples.extend([count+4, count+min(119, max(real)-1), count+179])
            for i in range(180):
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
                raw = overlay(base, shown, i+1, rows, 180).tobytes()
                stream.update(raw)
                proc.stdin.write(raw)
                count += 1
            print("RENDER", key, real, count, flush=True)
    require(proc.returncode == 0 and count == 720 and captures == sum(max(c["real"]) for c in timeline),
            "Render or encoding failed")
    sheets = verify_movie(tmp, count, samples, OUT, "dance")
    require(digest(RUN / "results.json") == RESULTS, "Changed results during recording")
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
    if cli.parse_args().check:
        prepared = prepare()
        _, meta, takes, _, _ = prepared
        for key in KEYS:
            title(key, meta[key]["name"], [takes[key][tag] for tag in TAGS])
        print("CPU ONLY OK", flush=True)
        return
    require(not MOVIE.exists(), "Refusing to overwrite existing dance video")
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "pid.txt").write_text(str(os.getpid()), encoding="ascii")
    sys.path[:0] = [str(ROOT), str(ROOT / "source/pmx_prototype")]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": 1280, "height": 720, "renderer": "RaytracedLighting",
                         "anti_aliasing": 1, "extra_args": ["--/app/asyncRendering=false"]})
    code = 1
    try:
        record(app, prepare())
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
