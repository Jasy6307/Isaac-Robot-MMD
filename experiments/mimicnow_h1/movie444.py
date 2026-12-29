"""Replay the first accepted-archive replica for each U4.4.4b comparison, in a shared Kit viewport.

python experiments/mimicnow_h1/movie444.py --check
python experiments/mimicnow_h1/movie444.py
python experiments/mimicnow_h1/movie444.py --matrix --clips C01 S13 N193 N002 --name paired
python experiments/mimicnow_h1/movie444.py --volumes 1 2
python experiments/mimicnow_h1/movie444.py --matrix --all
python experiments/mimicnow_h1/movie444.py --suite

The two pilot volumes and six retained volumes partition the 111 IDs exactly once.
Without --matrix: baseline on revised, revised target, adapted on revised, adapted on previous.
With --matrix: baseline/adapted on previous, then baseline/adapted on revised. Both modes
show per-step inclination from vertical and the larger absolute forearm twist of the two sides.
"""
import argparse
import os
from pathlib import Path
import re
import sys
import traceback
from unittest.mock import patch

import numpy as np

import movie443 as film
from render44 import ROOT, MEDIA, WIDTH, HEIGHT, digest, read, require


WORK = ROOT / "output/mimicnow_h1/U444"
BASE = film.RUN / "eval"
MANIFEST = film.RUN / "library/manifest.json"
BASE_MODEL = "ff64e963d48ecc867e41aad21eb1467111a5c1de9f5a283d5a6be4895d4b09be"
# Choose before looking at the adapted controller. Include high tilt and high twist,
# historical successes, single support and difficult high-speed movements.
OVERVIEW = "C01 S02 S13 A07 A17 N193 N145 N169 N067 N035 N217 N002".split()
SHARED_OVERLAY = film.overlay


def archives(folder):
    hashes = {k: digest(folder / (k+".json")) for k in ("plan", "summary", "audit")}
    plan, summary, audit = [read(folder / (k+".json")) for k in hashes]
    require(audit["verified"] and audit["plan"] == summary["plan"] == hashes["plan"]
            and audit["summary"] == hashes["summary"], f"Stale acceptance at {folder}")
    require(summary["model"] == audit["model"] == digest(Path(summary["checkpoint"])),
            f"Changed weights at {folder}")
    require((summary["physics_hz"], summary["control_hz"], summary["hold_steps"],
             audit["repetitions"]) == (120, 30, 60, 16), f"Unexpected evaluation protocol at {folder}")
    return folder, plan, summary, audit, hashes


def split(manifest):
    pilot = [k for k, m in manifest.items() if m["pilot"]]
    retained = [k for k, m in manifest.items() if m["group"] == "retained"]
    require(len(pilot) == 24 and len(retained) == 87 and len(set(retained+pilot)) == 111,
            "Expected the sealed 87 + 24 split")
    return [pilot[:12], pilot[12:]] + [retained[i:i+15] for i in range(0, 87, 15)]


def measures(row, x):
    # R in the world frame occupies indices [3:12], with R[2,2] in column 11.
    row["tilt"] = np.rad2deg(np.arccos(np.clip(x[:, 11], -1, 1)))
    row["twist"] = np.rad2deg(np.max(np.abs(x[:, [33, 46]]), axis=1))
    require(len(row["tilt"]) == len(row["poses"]) and np.isfinite(row["twist"]).all(),
            row["key"] + " invalid overlay data")


def layout(old, new, key, meta, matrix, fk):
    original, revised = (("raw_", "new_") if meta["pilot"] else ("old_", "fix_"))
    actual, refs, items = {}, {}, {}
    for version, inputs in [("baseline", old), ("adapted", new)]:
        for prefix, tag in [(original, "原参考"), (revised, "新参考")]:
            name = prefix + key
            expected = meta["ref_hash" if prefix == revised else "previous_hash"]
            require(inputs[1][name]["ref_hash"] == expected, name+" reference mismatch")
            if not matrix and version == "baseline" and prefix == original:
                continue
            ref, take, stats = film.load_take(inputs[0], name, *inputs[1:4], fk)
            result = inputs[2]["items"][name]["outcomes"]
            require(len(result) == 16 and all(i in (0, 1) for i in result), name+" invalid outcome")
            with np.load(inputs[0] / (name+".npz"), allow_pickle=False) as data:
                measures(take, data["x"][1:])
            if prefix == revised:
                ref["native_steps"] = take["native_steps"] = meta["native_steps"]
            if version == "adapted":
                refs[prefix] = ref
                if prefix == revised and not matrix:
                    with np.load(inputs[1][name]["path"], allow_pickle=False) as data:
                        measures(ref, data["x"][1:])
                    ref.update(label="新版运动学目标", controller=None)
            label = ("基线 L" if version == "baseline" else "适配 L") + " · " + tag
            take.update(label=label, controller=version, passes=sum(result))
            actual[version, prefix] = take
            items[version+"/"+name] = dict(stats, passes=sum(result))
    require(all(np.array_equal(r["origin"], actual["adapted", revised]["origin"]) for r in actual.values()),
            key+" unmatched replica origins")
    if matrix:
        rows = [actual[v, p] for p in (original, revised) for v in ("baseline", "adapted")]
    else:
        rows = [actual["baseline", revised], refs[revised], actual["adapted", revised],
                actual["adapted", original]]
    # Keep both planned camera paths available even if every measured column stops early.
    # The reference with the longer duration leads. Favour the revised reference on ties.
    camera, pan = film.frame_camera([refs[revised], refs[original], *rows], 4)
    length = max(r["planned"] for r in rows)
    pan = pan[:max(len(r["poses"]) for r in rows)]
    columns = [dict(key=r["key"], kind=r["kind"], controller=r["controller"], label=r["label"],
                    steps=len(r["poses"]), planned=r["planned"], passes=r.get("passes"),
                    frozen_frames=length-len(r["poses"])) for r in rows]
    title = meta["name"] + ("    ·    新版已校时重选" if meta["corrected"] else "")
    clip = dict(key=key, title=title, corrected=meta["corrected"], columns=columns,
                frames=length, camera=camera)
    return clip, rows, pan, items


def prepare(args, manifest, old, new, ids, fk):
    proof = dict(script=digest(Path(__file__)), shared=digest(Path(film.__file__)),
                 manifest=digest(MANIFEST), review=str(new[0]), hashes=new[4], model=new[2]["model"],
                 baseline_review=str(old[0]), baseline_hashes=old[4], baseline_model=old[2]["model"],
                 replica=0, hold_steps=60, fps=30, resolution=[WIDTH, HEIGHT], audio=False,
                 mode="matrix" if args.matrix else "compare", items={}, timeline=[],
                 description="First replica verdict and number passing out of 16. Tilt = angle between pelvis "
                             "local Z and world Z. Twist = max absolute left/right forearm twist per frame. "
                             "Measured columns freeze after their last measured frame.")
    offset, cuts = 0, []
    for key in ids:
        clip, rows, pan, items = layout(old, new, key, manifest[key], args.matrix, fk)
        clip["start"] = offset
        proof["timeline"].append(clip)
        proof["items"].update(items)
        offset += clip["frames"]
        cuts.append((clip, rows, pan))
        print("INPUT", key, clip["frames"], [c["steps"] for c in clip["columns"]], flush=True)
    proof["frames"] = offset
    return proof, cuts, fk.names


def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (WIDTH, HEIGHT), "#101b2b")
    d = ImageDraw.Draw(base)
    fit(d, (20, 24), 500, clip["key"]+"    "+clip["title"], 23)
    fit(d, (1260, 24), 505, "U4.4.4b    ·    首次实测结果  /  16 次通过数    ·    120 / 30 Hz",
        17, "#c7d6eb", "rm", False)
    for j, r in enumerate(rows):
        a, b, tint = j*320, (j+1)*320, film.COLORS[j]
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        d.rectangle((a, 83, b-1, 85), fill=tint)
        if r["kind"] == "actual":
            fit(d, (a+12, 64), 149, r["label"], 18, tint)
            fit(d, (b-12, 64), 143, f"{verdict(r['row'])}  {r['passes']}/16", 16,
                "#8bf1cc" if r["row"]["passed"] else "#ffad9b", "rm")
        else:
            fit(d, (a+12, 64), 296, r["label"]+"   ·   "+r["key"], 18, tint)
        d.rectangle((a+14, 626, b-14, 631), fill="#344763")
        boundary = round(b-14-292*film.HOLD/r["planned"])
        d.line((boundary, 623, boundary, 634), fill="#fdf7de", width=2)
    return base


def overlay(base, clip, rows, images, step):
    from PIL import ImageDraw
    from video44 import fit
    im = SHARED_OVERLAY(base, clip, rows, images, step)
    d = ImageDraw.Draw(im)
    for j, row in enumerate(rows):
        # The inherited overlay already marks ended columns. Do not show synthetic measurements.
        if step <= len(row["poses"]):
            a = j*320
            d.rounded_rectangle((a+10, 97, a+310, 127), 6, fill="#263447")
            line = f"骨盆倾角 {row['tilt'][step-1]:.1f}°     前臂扭转 {row['twist'][step-1]:.1f}°"
            fit(d, (a+160, 111), 286, line, 16, "#e3eefb", "mm", False)
    return im


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=WORK / "eval")
    cli.add_argument("--matrix", action="store_true")
    cli.add_argument("--check", action="store_true", help="CPU archive checks and in-memory labels only")
    cli.add_argument("--name", help="Output basename for a single film")
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--clips", nargs="+", help="Motion IDs without old_/fix_/raw_/new_ prefixes")
    choice.add_argument("--volumes", nargs="+", type=int, choices=range(1, 9))
    choice.add_argument("--all", action="store_true", help="Render all eight volumes in one Kit launch")
    choice.add_argument("--suite", action="store_true", help="Overview, then all eight matrix films in the same Kit")
    return cli.parse_args()


def jobs(args, manifest):
    if args.suite:
        require(not args.matrix and not args.name, "--suite selects both layouts and their standard names")
        for matrix in (False, True):
            options = vars(args) | dict(suite=False, matrix=matrix, all=matrix)
            yield from jobs(argparse.Namespace(**options), manifest)
        return
    parts = split(manifest)
    ids = set(sum(parts, []))
    selected = list(range(1, 9)) if args.all else args.volumes
    mode = "matrix" if args.matrix else "compare"
    if selected:
        require(len(set(selected)) == len(selected) and (not args.name or len(selected) == 1),
                "Specify each volume once. --name is for one film.")
        films = [(f"{mode}_{j:02d}", parts[j-1]) for j in selected]
    else:
        films = [(mode, args.clips or OVERVIEW)]
    for default, clips in films:
        name = args.name or default
        require(re.fullmatch(r"[\w-]+", name) and len(set(clips)) == len(clips) and set(clips) <= ids,
                "Choose a simple filename and unique IDs from the 87 + 24 set")
        video = MEDIA / "Anon_H1_U444" / (name+".mp4")
        folder = WORK / "render" / name
        require(args.check or (not folder.exists() and not video.exists()), f"Destination exists for {name}")
        yield argparse.Namespace(**vars(args), source=False, video=video, folder=folder), clips


def run(app, tasks, manifest, old, new):
    import torch
    from src.kinematics import Kinematics
    from src.robot import load
    torch.set_num_threads(1)
    fk = Kinematics(load())
    # Every volume uses the same four actors. Keep the stage alive between encoders.
    scene = film.scene
    viewport = None

    def shared_scene(names, count, markers):
        nonlocal viewport
        require(names == fk.names and count == 4 and not markers, "Unexpected stage requested")
        if viewport is None:
            viewport = scene(names, count, markers)
        return viewport

    for args, clips in tasks:
        colors = ("#ffc189", "#73efd2", "#ffc189", "#73efd2") if args.matrix else (
            "#ffc189", "#adc8fa", "#73efd2", "#cbb9ff")
        # Scope only the graphics callbacks. Retain the historical stage, encoder, PTS
        # verification, proof generation and camera logic without editing the old script.
        with patch.multiple(film, title=title, overlay=overlay, COLORS=colors, scene=shared_scene):
            prepared = prepare(args, manifest, old, new, clips, fk)
            if args.check:
                film.check(prepared)
            else:
                if args is not tasks[0][0]:
                    start_volume(args)
                film.record(app, prepared, args)
            for path, sha in old[4].items():
                require(digest(BASE / (path+".json")) == sha, "Changed baseline "+path)
            require(digest(MANIFEST) == prepared[0]["manifest"], "Changed reference library")


def start_volume(task):
    task.folder.mkdir(parents=True, exist_ok=False)
    (task.folder/"pid.txt").write_text(str(os.getpid()), encoding="ascii")


def main():
    args = arguments()
    manifest = read(MANIFEST)
    tasks = list(jobs(args, manifest))
    old, new = archives(BASE), archives(args.run)
    require(old[2]["model"] == BASE_MODEL != new[2]["model"], "Expected baseline and updated weights")
    if args.check:
        run(None, tasks, manifest, old, new)
        return
    start_volume(tasks[0][0])
    sys.path[:0] = [str(ROOT), str(ROOT / "source/pmx_prototype")]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": WIDTH, "height": HEIGHT, "renderer": "RaytracedLighting",
                         "anti_aliasing": 1, "extra_args": ["--/app/asyncRendering=false"]})
    status = 1
    try:
        run(app, tasks, manifest, old, new)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    main()
