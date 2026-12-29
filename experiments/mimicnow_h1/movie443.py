"""U4.4.3 paired retargeting and frozen-L playback, one viewport, measured frames only.

Examples:
  python experiments/mimicnow_h1/movie443.py --clips A17 N001 --check
  python experiments/mimicnow_h1/movie443.py --clips A17 N001
  python experiments/mimicnow_h1/movie443.py --source --clips new_N001 --name markers
  python experiments/mimicnow_h1/movie443.py --single --clips fix_A17 raw_N001 --name selected
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from render44 import ROOT, MEDIA, WIDTH, HEIGHT, LEVEL, DISTANCE, read, digest, require, save


HERE = Path(__file__).resolve().parent
RUN = ROOT / "output/mimicnow_h1/U443"
LIB = ROOT / "output/mocap_full_20261229"
HOLD = 60
MATES = {"old": ("old", "fix"), "fix": ("old", "fix"), "raw": ("raw", "new"), "new": ("raw", "new")}
LABELS = {"old": "历史参考", "fix": "修复参考", "raw": "初版参考", "new": "新版参考"}
COLORS = ("#adc8fa", "#ffc189", "#aadadf", "#73efd2")


def select(plan, args):
    requested = args.clips or list(plan)
    result = []
    for token in requested:
        require(re.fullmatch(r"[A-Za-z0-9_-]+", token), "Invalid clip ID")
        if args.single:
            require(token in plan, f"Use a global ID with --single: {token}")
            pair = (token,)
        else:
            prefix, _, suffix = token.partition("_")
            if prefix in MATES:
                candidates = [MATES[prefix]]
            else:
                suffix = token
                candidates = [p for p in (MATES["old"], MATES["raw"])
                              if all(t+"_"+suffix in plan for t in p)]
            require(len(candidates) == 1, f"Choose a paired ID or use --single: {token}")
            pair = tuple(tag+"_"+suffix for tag in candidates[0])
            if not all(k in plan for k in pair) and not args.clips:
                continue
        require(all(k in plan for k in pair), f"Missing {pair} in plan. Use --single to view unpaired entries.")
        if pair not in result:
            result.append(pair)
    require(result, "No playable entries")
    return result


def links(fk, x):
    """H1 [p,R,v,w,q,qd] to USD local XYZ and XYZW for the archived rig."""
    import torch
    from src.spec import convert
    s = torch.as_tensor(x, dtype=torch.float64, device="cpu")
    p, r, _, _ = fk(s[:, :3], s[:, 3:12].reshape(-1, 3, 3), s[:, 12:15], s[:, 15:18],
                    s[:, 18:49], s[:, 49:])
    pos = convert(p, inverse=True).numpy()
    rot = convert(r, "rotation", inverse=True).numpy()
    q = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(*pos.shape[:2], 4)
    return np.concatenate((pos, q), axis=-1)


def load_take(folder, key, plan, summary, audit, fk):
    spec, item, checked = plan[key], summary["items"][key], audit["items"][key]
    measured, target = folder / (key+".npz"), Path(spec["path"])
    row = item["movie"]
    require(digest(target) == spec["ref_hash"] == item["ref_hash"] == checked["ref_hash"] and
            digest(measured) == row["sha256"] == checked["sha256"], f"{key} changed reference or trajectory")
    n, planned = row["steps"], row["planned"]
    require(0 < n <= planned == item["planned"] and planned > HOLD and row["passed"] == (not row["fail"])
            and (n == planned or "termination" in row["fail"]), f"{key} invalid steps")
    require(row["passed"] == bool(item["outcomes"][0]) == checked["first"]
            and item["durations"][0] == n == checked["durations"][0]
            and row["fail"] == checked["reasons"][0] and item["slot"] == checked["slot"], f"{key} replica")
    with np.load(target, allow_pickle=False) as z:
        x = z["x"].astype(np.float32)
    require(x.shape == (planned+1, 80) and np.isfinite(x).all() and
            np.allclose(x[-HOLD:], x[-1], atol=1e-6), f"{key} reference and hold length")
    with np.load(measured, allow_pickle=False) as z:
        names = z["names"].tolist()
        data = {k: z[k] for k in ("poses", "q", "xy", "force", "height", "origin", "x")}
    require(len(names) == 35 and set(names) == set(fk.names), key+" rig")
    for k, shape in (("poses", (n, 35, 7)), ("q", (n,)), ("xy", (n,)), ("force", (n, 2)),
                     ("height", (n,)), ("origin", (3,)), ("x", (n+1, 80))):
        require(data[k].shape == shape and np.isfinite(data[k]).all(), f"{key} invalid {k}")
    # Both x arrays contain reset as row zero. The first scored pose is row one.
    actual = data.pop("x")[1:]
    poses = data["poses"][:, [names.index(i) for i in fk.names]].astype(float)
    rebuilt = links(fk, actual)
    err = float(np.abs(rebuilt[..., :3] - poses[..., :3]).max())
    quat = (rebuilt[..., 3:] * poses[..., 3:]).sum(-1, keepdims=True)
    rot_err = float(np.abs(rebuilt[..., 3:] - np.where(quat < 0, -1., 1.) * poses[..., 3:]).max())
    require(err < 5e-5 and rot_err < 5e-5, f"{key} measured FK mismatch {err}, {rot_err}")
    data["poses"] = poses
    xy = np.linalg.norm(actual[:, :2] - x[1:n+1, :2], axis=1)
    q = np.rad2deg(np.abs(actual[:, 18:49]-x[1:n+1, 18:49]).mean(1))
    require(np.allclose(data["height"], actual[:, 2], atol=1e-6) and
            np.allclose(data["xy"], xy, atol=2e-6) and np.allclose(data["q"], q, atol=4e-5)
            and np.isclose(row["q_deg"], data["q"].mean(dtype=float), atol=1e-6)
            and np.isclose(row["xy_m"], data["xy"].mean(dtype=float), atol=1e-6), key+" tracking errors")
    ref = links(fk, x[1:])
    stats = dict(name=spec["name"], ref_hash=spec["ref_hash"], **row, slot=item["slot"], origin=data["origin"].tolist(),
                 max_link_m=err, max_quat_error=rot_err, hold_measured=max(0, n-planned+HOLD))
    label = LABELS.get(key.partition("_")[0], "参考")
    return (dict(kind="ref", key=key, label=label, poses=ref, height=x[1:, 2], planned=planned),
            dict(kind="actual", key=key, label="冻结 L 实测", row=row, planned=planned, **data), stats)


def source_points(key, info):
    """Normalize only the viewing direction and crop; never retime or smooth marker motion."""
    path = LIB / info["row"]["归一化相对路径"]
    require(digest(path) == info["input_hash"], key+" marker archive changed")
    start, n = info["start"], info["steps"]
    with np.load(path, allow_pickle=False) as z:
        p = z["p"][start:start+n+1].astype(float)
    require(p.shape == (n+1, 18, 3) and np.isfinite(p).all(), key+" marker window")
    lateral = p[0, 3, :2] - p[0, 10, :2]
    lateral /= np.linalg.norm(lateral)
    horizontal = (p[:, :, :2] - p[:, :1, :2]) @ lateral
    floor = float(p[:, [5, 6, 12, 13], 2].min())
    scale = min(126./max(.1, abs(horizontal).max()), 456./max(.2, p[..., 2].max()-floor))
    coords = np.stack([160+horizontal*scale, 492-(p[..., 2]-floor)*scale], -1)
    return dict(kind="source", label="源点位", key=key, planned=n, coords=coords[1:],
                corrected=info["corrected"], start=start, sha256=info["input_hash"])


def frame_camera(rows, columns):
    """One common projection per clip. Translation compensation never changes measured errors."""
    tracks = [r for r in rows if r["kind"] != "source"]
    lead = max((r for r in tracks if r["kind"] == "ref"), key=lambda r: len(r["poses"]))
    pan = gaussian_filter1d(lead["poses"][:, 0, :2], 5, axis=0, mode="nearest")
    positions = [r["poses"][..., :3] for r in tracks]
    span = max(float(np.ptp(p[:, :, 0], axis=1).max()) for p in positions)
    height = max(float(np.abs(p[:, :, 2]-LEVEL).max()) for p in positions)
    cell = WIDTH / columns
    scale = min(239., (cell-74)/max(1., span), 226./max(.85, height))
    radius = (cell-72)/(2*scale)
    for r in tracks:
        poses = r["poses"].copy()
        xy = poses[..., :2]-pan[:len(poses), None]
        low, high = xy.min(axis=1), xy.max(axis=1)
        centre = (low+high)*.5
        shift = gaussian_filter1d(centre-np.clip(centre, [-.08, -.20], [.08, .20]), 2, axis=0, mode="nearest")
        shift[:, 0] = np.clip(shift[:, 0], high[:, 0]-radius, low[:, 0]+radius)
        poses[..., :2] = xy-shift[:, None]
        r["display"] = poses
    camera = dict(px_per_m=scale, spacing=cell/scale, focal_mm=scale*DISTANCE*36/WIDTH,
                  pan_reference=lead["key"])
    return camera, pan


def prepare(args):
    import torch
    from src.kinematics import Kinematics
    from src.robot import load
    torch.set_num_threads(1)
    folder = args.run
    hashes = {k: digest(folder / (k+".json")) for k in ("plan", "summary", "audit")}
    plan, summary, audit = [read(folder / (k+".json")) for k in ("plan", "summary", "audit")]
    require(audit["verified"] and audit["plan"] == hashes["plan"] and audit["summary"] == hashes["summary"],
            "Acceptance audit missing or stale")
    require(digest(Path(summary["checkpoint"])) == summary["model"] == audit["model"], "Frozen weights changed")
    require(summary["plan"] == hashes["plan"] and summary["physics_hz"] == 120 and
            summary["control_hz"] == 30 and summary["hold_steps"] == HOLD, "Unexpected evaluation protocol")
    sources = read(RUN / "sources.json")
    fk = Kinematics(load())
    proof = dict(script=digest(Path(__file__)), review=str(folder), hashes=hashes, model=summary["model"],
                 replica=0, hold_steps=HOLD, fps=30, resolution=[WIDTH, HEIGHT], audio=False,
                 mode="source" if args.source else "single" if args.single else "compare", items={}, timeline=[])
    if args.source:
        proof["sources"] = digest(RUN / "sources.json")
    cuts, offset = [], 0
    for pair in select(plan, args):
        rows = []
        for key in pair:
            ref, actual, stats = load_take(folder, key, plan, summary, audit, fk)
            proof["items"][key] = stats
            rows.extend([ref, actual])
        if len(rows) == 4:
            require(np.array_equal(rows[1]["origin"], rows[3]["origin"]), f"{pair} unmatched positions")
        short = pair[-1].partition("_")[2] or pair[-1]
        for row in rows:
            if row["key"].startswith(("fix_", "new_")):
                row["native_steps"] = sources[short]["steps"]
                if sources[short]["corrected"] and row["kind"] == "ref":
                    row["label"] = "校时重选"
        if args.source:
            marker = source_points(short, sources[short])
            rows = [marker, rows[0], rows[2], rows[3]]
        camera, pan = frame_camera(rows, len(rows))
        length = max(r["planned"] for r in rows)
        columns = []
        for r in rows:
            n = len(r["coords"] if r["kind"] == "source" else r["poses"])
            cols = dict(key=r["key"], kind=r["kind"], steps=n, planned=r["planned"], frozen_frames=length-n)
            if r["kind"] == "source":
                cols.update(sha256=r["sha256"], start=r["start"], corrected=r["corrected"])
            columns.append(cols)
        entry = dict(key=pair[-1] if args.single else short, title=plan[pair[-1]]["name"], columns=columns,
                     start=offset, frames=length, camera=camera)
        proof["timeline"].append(entry)
        cuts.append((entry, rows, pan))
        print("INPUT", entry["key"], length, [(c["key"], c["steps"]) for c in columns], flush=True)
        offset += length
    proof["frames"] = offset
    return proof, cuts, fk.names


def scene(names, columns, markers):
    import omni.usd
    from pxr import Gf, UsdGeom
    from omni.kit.viewport.utility import get_active_viewport
    from source.pmx_prototype.runtime.physical_character import SkinBridge
    from source.pmx_prototype.runtime.character_appearance import DefaultCharacterLook
    from src.dual_skin import SharedPose

    manifest = read(ROOT / "output/anon_physical_v4_plagenhoef_female_v1/manifest.json")
    cfg = Path(__file__).parent / "configs"
    for name, body in read(cfg / "anon_v4.json")["bodies"].items():
        x, y, z = body["rest"]
        manifest["links"][name]["origin"] = [y, -x, z - manifest["lift"]]
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    floor = UsdGeom.Mesh.Define(stage, "/World/Floor")
    floor.CreatePointsAttr([(-30, -30, -.006), (30, -30, -.006), (30, 30, -.006), (-30, 30, -.006)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateSubdivisionSchemeAttr("none")
    floor.CreateDisplayColorAttr([(.24, .28, .32)])
    grid = UsdGeom.BasisCurves.Define(stage, "/World/Grid")
    points = []
    for i in range(-20, 21):
        points.extend([(i, -20, -.003), (i, 20, -.003), (-20, i, -.003), (20, i, -.003)])
    grid.CreatePointsAttr(points)
    grid.CreateCurveVertexCountsAttr([2] * (len(points) // 2))
    grid.CreateTypeAttr("linear")
    grid.CreateWidthsAttr([.006])
    grid.SetWidthsInterpolation("constant")
    grid.CreateDisplayColorAttr([(.4, .46, .5)])
    translate = grid.AddTranslateOp()
    actors = []
    for i in range(int(markers), columns):
        root = f"/World/Column{i}"
        parent = UsdGeom.Xform.Define(stage, root)
        position = parent.AddTranslateOp()
        rig = root + "/Anon"
        stage.DefinePrim(rig).GetReferences().AddReference((cfg / "anon_h1_symmetric.usda").as_posix())
        for branch in ("Bodies", "Joints"):
            stage.GetPrimAtPath(rig + "/" + branch).SetActive(False)
        bridge = SkinBridge(stage, dict(manifest, root=rig), names)
        actors.append((position, SharedPose([bridge]), DefaultCharacterLook(stage, character_root=rig + "/Visual")))
    lens = UsdGeom.Camera.Define(stage, "/World/Camera")
    lens.CreateHorizontalApertureAttr(36.)
    lens.CreateVerticalApertureAttr(20.25)
    focal = lens.CreateFocalLengthAttr()
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, -DISTANCE, 1.8), Gf.Vec3d(0, 0, LEVEL), Gf.Vec3d(0, 0, 1))
    lens.AddTransformOp().Set(transform.GetInverse())
    vp = get_active_viewport()
    vp.camera_path = "/World/Camera"
    vp.set_texture_resolution((WIDTH, HEIGHT))

    def publish(i, data, pan, camera):
        if i == 0:
            focal.Set(float(camera["focal_mm"]))
            for col, (pos, _, _) in enumerate(actors, int(markers)):
                pos.Set(Gf.Vec3d((col-(columns-1)*.5)*camera["spacing"], 0., 0.))
        translate.Set(Gf.Vec3d(-float(pan[0]), -float(pan[1]), 0.))
        for (_, actor, look), poses in zip(actors, data):
            actor.update(poses[min(i, len(poses)-1)])
            look.update(i)
    return publish, vp


def markers(r, step):
    from PIL import Image, ImageDraw
    # Source, pelvis / neck / head, paired leg and arm chains, chest. Show the original 18 samples.
    pts = np.rint(r["coords"][min(step, r["planned"])-1]).astype(int)
    pts = [tuple(v) for v in pts.tolist()]
    im = Image.new("RGB", (320, 529), "#202f42")
    d = ImageDraw.Draw(im)
    for y in range(42, 493, 50):
        d.line((0, y, 319, y), fill="#2b3e52")
    d.line((0, 493, 319, 493), width=2, fill="#50627b")
    for chain, tint in [([0,17,1,2], "#e1ecfc"), ([0,3,4,5,6], "#82e1da"), ([17,7,8,9], "#82e1da"),
                        ([0,10,11,12,13], "#ffc18e"), ([17,14,15,16], "#ffc18e")]:
        d.line([pts[i] for i in chain], tint, 4, joint="curve")
        for j in chain:
            x, y = pts[j]
            d.ellipse((x-5,y-5,x+5,y+5), fill=tint, outline="#142437")
    return im


def title(clip, rows):
    from PIL import Image, ImageDraw
    from video44 import fit, verdict
    base = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(base)
    fit(d, (20, 24), 466, clip["key"]+"    "+clip["title"], 23)
    fit(d, (1260, 24), 405, "U4.4.3    ·    冻结 L    /    首次实测   120 / 30 Hz", 17, "#c7d6eb", "rm", False)
    width = WIDTH // len(rows)
    for j, r in enumerate(rows):
        a, b = j*width, (j+1)*width
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        color = COLORS[j]
        d.rectangle((a, 83, b-1, 85), fill=color)
        if r["kind"] == "actual":
            row = r["row"]
            left = {"old":"历史", "fix":"修复", "raw":"初版", "new":"新版"}.get(r["key"].partition("_")[0], "")
            fit(d, (a+14, 64), width-115, f"{left}实测  ·  冻结 L", 18, color)
            fit(d, (b-14, 64), 84, verdict(row), 17, "#8bf1cc" if row["passed"] else "#ffad9b", "rm")
        elif r["kind"] == "ref":
            fit(d, (a+14, 64), width-28, r["label"]+"   ·   "+r["key"], 18, color)
        else:
            fit(d, (a+14, 64), width-28, "重定向前    ·    18 个源点位", 18, color)
        d.rectangle((a+14, 626, b-14, 631), fill="#344763")
        if r["kind"] != "source":
            boundary = round(b-14-(width-28)*HOLD/r["planned"])
            d.line((boundary, 623, boundary, 634), fill="#fdf7de", width=2)
    return base


def overlay(base, clip, rows, images, step):
    from PIL import Image, ImageDraw
    from video44 import fit, font
    im = base.copy()
    d = ImageDraw.Draw(im)
    d.text((640, 24), f"{step/30:.2f} / {clip['frames']/30:.2f} s", anchor="mm", font=font(20, True), fill="#dfedfa")
    width = WIDTH // len(rows)
    for j, r in enumerate(rows):
        a, b, mid = j*width, (j+1)*width, (j+.5)*width
        source = r["kind"] == "source"
        actual = r["kind"] == "actual"
        n = clip["columns"][j]["steps"]
        planned = r["planned"]
        done = step > n
        term = actual and "termination" in r["row"]["fail"]
        terminal = term and step >= n
        im.paste(markers(r, step) if source else Image.fromarray(images[j]), (a, 86))
        if j:
            d.line((a, 47, a, 719), fill="#526680" if j != 2 else "#8ca1bd", width=2)
        count = min(step, n)
        tint = "#ffac9b" if terminal else COLORS[j]
        d.rectangle((a+14, 626, round(a+14+(width-28)*count/planned), 631), fill=tint)
        phase = "源动作" if source else "动作" if step <= planned-HOLD else "末帧保持"
        if r.get("native_steps", planned) < step <= planned-HOLD:
            phase = "减速续步"
        if done:
            phase = "已终止" if term else "已结束"
            d.rounded_rectangle((a+10, 97, a+166, 129), 6, fill="#57313b" if term else "#263447")
            d.text((a+88, 112), phase+" · 定格", font=font(18, True), anchor="mm", fill="#ffdccb" if term else "#bfd1e7")
        elif terminal:
            phase = "终止帧"
        elif step == planned:
            phase = "跑满全程"
        d.text((a+14, 651), phase, font=font(17, True), anchor="lm", fill=tint)
        fit(d, (b-14, 651), width-123, f"{count:03d} / {planned} 步", 17, "#edf1ff", "rm")
        if done:
            line = "终止后无实测数据" if term else f"结束于 {n/30:.2f} s"
        elif source:
            line = ("校时后源窗" if r["corrected"] else "源点位") + "   ·   左侧青色   右侧橙色"
        elif actual:
            line = f"骨盆误差 {100*r['xy'][step-1]:.1f} cm    关节 {r['q'][step-1]:.1f}°"
        else:
            line = f"运动学目标    ·    骨盆高 {100*r['height'][step-1]:.1f} cm"
        fit(d, (mid, 688), width-20, line, 16, "#ffc3b6" if terminal else "#cfdff1", "mm", False)
    return im


def check(prepared):
    proof, cuts, _ = prepared
    for clip, rows, pan in cuts:
        base = title(clip, rows)
        blank = [np.zeros((529, WIDTH//len(rows), 3), dtype=np.uint8)] * len(rows)
        frames = {1, clip["frames"], *(c["steps"] for c in clip["columns"]),
                  *(min(clip["frames"], c["steps"]+1) for c in clip["columns"])}
        for step in frames:
            im = overlay(base, clip, rows, blank, step)
            require(im.size == (WIDTH, HEIGHT), "Unexpected frame size")
    print("CPU ONLY OK", proof["frames"], "frames", flush=True)


def record(app, prepared, args):
    from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb
    from video44 import FF, verify_movie
    proof, cuts, names = prepared
    columns = len(cuts[0][1])
    width = WIDTH//columns
    publish, vp = scene(names, columns, args.source)
    stream = hashlib.sha256()
    samples, count, captures = [], 0, 0
    tmp = args.folder / "pending.mp4"
    with subprocess.Popen([FF, "-v", "error", "-n", "-f", "rawvideo", "-s", "1280x720", "-pix_fmt", "rgb24",
                           "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "5",
                           "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(tmp)], stdin=subprocess.PIPE) as proc:
        for clip, rows, pan in cuts:
            poses = [r["display"] for r in rows if r["kind"] != "source"]
            n = clip["frames"]
            counts = [c["steps"] for c in clip["columns"]]
            samples.extend([count, count+min(n-2, n//2, min(counts)), count+n-1])
            base = title(clip, rows)
            images = [None]*columns
            for i in range(n):
                if i < len(pan):
                    publish(i, poses, pan[i], clip["camera"])
                    for _ in range(35 if not captures else 5 if i == 0 else 1):
                        app.update()
                    if not captures:
                        vp.camera_path = "/World/Camera"
                        app.update()
                    for _ in range(8):
                        rgb = _capture_viewport_rgb()
                        if rgb is not None and rgb.shape == (720, 1280, 3):
                            break
                        app.update()
                    else:
                        raise RuntimeError("Unexpected viewport")
                    captures += 1
                    # Stop updating the complete column including the moving floor at its final measured step.
                    for j in range(int(args.source), columns):
                        if i < counts[j]:
                            images[j] = rgb[86:615, j*width:(j+1)*width].copy()
                raw = overlay(base, clip, rows, images, i+1).tobytes()
                stream.update(raw)
                proc.stdin.write(raw)
                count += 1
            print("RENDER", clip["key"], counts, count, flush=True)
    require(proc.returncode == 0 and count == proof["frames"] and captures == sum(len(p) for _, _, p in cuts),
            "Render or encoding failed")
    sheets = verify_movie(tmp, count, samples, args.folder, "preview")
    for key, sha in proof["hashes"].items():
        require(digest(args.run / (key+".json")) == sha, "Changed acceptance "+key)
    proof.update(captures=captures, samples=samples, sheets=sheets, raw_rgb_sha256=stream.hexdigest(),
                 file=str(args.video), sha256=digest(tmp))
    args.video.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(args.video)
    save(args.folder / "audit.json", proof)
    print("VERIFIED", count, args.video, flush=True)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN/"eval", help="Folder containing plan, summary, audit and takes")
    cli.add_argument("--clips", nargs="+", help="Suffixes or global IDs. Defaults to all complete pairs")
    cli.add_argument("--name", help="New video basename, also names the render audit folder")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--single", action="store_true", help="Two columns per global ID (target and rollout)")
    mode.add_argument("--source", action="store_true", help="Source points, old target, new target, new rollout")
    cli.add_argument("--check", action="store_true", help="CPU audit and in-memory labels only")
    args = cli.parse_args()
    args.name = args.name or ("source" if args.source else "single" if args.single else "compare")
    require(re.fullmatch(r"[\w-]+", args.name), "Choose a simple filename")
    args.video = MEDIA / "Anon_H1_U443" / (args.name+".mp4")
    args.folder = RUN / "render" / args.name
    return args


def main():
    args = arguments()
    if args.check:
        check(prepare(args))
        return
    require(not args.video.exists(), f"Refusing to replace {args.video}")
    require((args.run/"audit.json").is_file(), "Run the acceptance audit first")
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder/"pid.txt").write_text(str(os.getpid()), encoding="ascii")
    sys.path[:0] = [str(ROOT), str(ROOT / "source/pmx_prototype")]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": WIDTH, "height": HEIGHT, "renderer": "RaytracedLighting",
                         "anti_aliasing": 1, "extra_args": ["--/app/asyncRendering=false"]})
    code = 1
    try:
        record(app, prepare(args), args)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == "__main__":
    main()
