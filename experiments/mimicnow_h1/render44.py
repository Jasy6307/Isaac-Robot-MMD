"""Publish three measured H1 link traces in one Kit viewport and reuse the scene for both films."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "output/mimicnow_h1/U44"
MEDIA = ROOT / "media/recordings"
MODES = ("forget", "size")
WIDTH, HEIGHT, FPS = 1280, 720, 30
DISTANCE, LEVEL = 20., .92


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok, context):
    if not ok:
        raise ValueError(context)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, default=WORK / "review")
    parser.add_argument("--render", type=Path, default=WORK / "render")
    return parser


def ended(row):
    return row["steps"] < row["planned"] or "termination" in row["fail"] or row.get("terminated", False)


def inputs(folder):
    path = folder / "plan.json"
    fingerprint = digest(path)
    plan = read(path)
    clips, layouts = plan["clips"], plan["layouts"]
    require(len(set(clips)) == len(clips) == 6 and all(re.fullmatch(r"[\w-]+", k) for k in clips), "Six motion IDs")
    require(set(layouts) == set(MODES) and layouts["forget"][:2] == ["U43", "AS"] and
            len(layouts["forget"]) == 3, "Unexpected comparison layout")
    chosen = layouts["forget"][2]
    require(re.fullmatch("[ABCD]S", chosen) and layouts["size"] == [chosen[0] + k for k in "SML"],
            "Capacity comparison must use the selected training scheme")
    tags = dict.fromkeys(layouts["size"] + layouts["forget"])
    names, takes = None, {}
    for key in clips:
        require(isinstance(plan["names"][key], str) and plan["names"][key].strip(), f"{key} missing title")
        takes[key] = {}
        planned = plan["items"]["U43"][key]["planned"]
        for tag in tags:
            row = plan["items"][tag][key]
            n = row["steps"]
            src = folder / tag / (key + ".npz")
            require(digest(src) == row["sha256"], f"{src} does not match plan")
            require(0 < n <= planned == row["planned"] and planned > 60 and
                    (not row["passed"] or not ended(row)), f"{src} duration or termination")
            with np.load(src, allow_pickle=False) as z:
                ids = z["names"].astype(str).tolist()
                if names is None:
                    names = ids
                require(len(ids) == len(set(ids)) == 35 and set(names) == set(ids) and "pelvis" in ids,
                        f"{src} link order")
                arrays = {k: z[k] for k in ("poses", "q", "xy", "force")}
            for field, shape in (("poses", (n, 35, 7)), ("xy", (n,)), ("q", (n,)), ("force", (n, 2))):
                value = arrays[field]
                require(value.shape == shape and np.isfinite(value).all(), f"{src} invalid {field}")
            arrays["poses"] = arrays["poses"][:, [ids.index(k) for k in names]].astype(np.float64)
            require(np.allclose(np.linalg.norm(arrays["poses"][:, :, 3:], axis=-1), 1, atol=2e-4),
                    f"{src} invalid quaternion")
            require(all(np.isclose(arrays[k].mean(), row[field], atol=1e-5, rtol=1e-5)
                        for k, field in (("q", "q_deg"), ("xy", "xy_m"))), f"{src} mean tracking score")
            takes[key][tag] = dict(row=row, **arrays)
    require(fingerprint == digest(path), "Plan changed while reading")
    return plan, fingerprint, names, takes


def camera_paths(names, takes):
    """Translate all links together for display only. Metrics always use the unmodified run."""
    from scipy.ndimage import gaussian_filter1d
    width, height = 0., 0.
    for tracks in takes.values():
        for t in tracks.values():
            pos = t["poses"][:, :, :3]
            width = max(width, float(np.ptp(pos[..., 0], axis=1).max()))
            height = max(height, float(np.abs(pos[..., 2] - LEVEL).max()))
    # One focal length across all takes. Reserve side margins for hands, hair and perspective.
    scale = min(228., 336. / max(1., width), 227. / max(.9, height))
    radius = 169. / scale
    camera = dict(px_per_m=scale, spacing=WIDTH / (3 * scale), focal_mm=scale * DISTANCE * 36 / WIDTH,
                  distance=DISTANCE, level=LEVEL, tracking={})
    pans = {}
    for key, tracks in takes.items():
        # The longest measured trajectory provides one smooth floor pan shared by both films.
        leader = max(tracks, key=lambda tag: len(tracks[tag]["poses"]))
        pelvis = tracks[leader]["poses"][:, names.index("pelvis"), :2]
        pan = pans[key] = gaussian_filter1d(pelvis, 5, axis=0, mode="nearest")
        camera["tracking"][key] = dict(leader=leader, max_adjust_m={})
        for tag, t in tracks.items():
            pos = t["poses"].copy()
            offset = pos[:, :, :2] - pan[:len(pos), None]
            lo, hi = offset.min(axis=1), offset.max(axis=1)
            mid = (lo + hi) / 2
            shift = gaussian_filter1d(mid - np.clip(mid, [-.10, -.28], [.10, .28]), 2, axis=0, mode="nearest")
            shift[:, 0] = np.clip(shift[:, 0], hi[:, 0] - radius, lo[:, 0] + radius)
            pos[:, :, :2] = offset - shift[:, None]
            t["display"] = pos
            camera["tracking"][key]["max_adjust_m"][tag] = float(np.linalg.norm(shift, axis=1).max())
    return camera, pans


def scene(camera):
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
    for i in range(3):
        root = f"/World/Column{i}"
        parent = UsdGeom.Xform.Define(stage, root)
        parent.AddTranslateOp().Set(Gf.Vec3d((i-1) * camera["spacing"], 0, 0))
        rig = root + "/Anon"
        stage.DefinePrim(rig).GetReferences().AddReference((cfg / "anon_h1_symmetric.usda").as_posix())
        for branch in ("Bodies", "Joints"):
            stage.GetPrimAtPath(rig + "/" + branch).SetActive(False)
        bridge = SkinBridge(stage, dict(manifest, root=rig), camera["names"])
        actors.append((SharedPose([bridge]), DefaultCharacterLook(stage, character_root=rig + "/Visual")))
    lens = UsdGeom.Camera.Define(stage, "/World/Camera")
    lens.CreateHorizontalApertureAttr(36.)
    lens.CreateVerticalApertureAttr(20.25)
    lens.CreateFocalLengthAttr(camera["focal_mm"])
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, -DISTANCE, 1.8), Gf.Vec3d(0, 0, LEVEL), Gf.Vec3d(0, 0, 1))
    lens.AddTransformOp().Set(transform.GetInverse())
    vp = get_active_viewport()
    vp.camera_path = "/World/Camera"
    vp.set_texture_resolution((WIDTH, HEIGHT))

    def publish(i, data, pan):
        translate.Set(Gf.Vec3d(-float(pan[0]), -float(pan[1]), 0.))
        for (actor, look), poses in zip(actors, data):
            actor.update(poses[min(i, len(poses)-1)])
            look.update(i)
    return publish, vp


def record(app, args, prepared):
    from source.pmx_prototype.ffmpeg_path import find_ffmpeg
    from source.train_workflow.utils.media.viewport_avi_recorder import _capture_viewport_rgb

    plan, fingerprint, names, takes, camera, pans = prepared
    publish, vp = scene(dict(camera, names=names))
    proof = dict(script=digest(Path(__file__)), plan=fingerprint, camera=camera, movies={})
    warm = True
    for mode in MODES:
        tags = plan["layouts"][mode]
        path = args.render / (mode + ".mkv")
        check = hashlib.sha256()
        timeline, count = [], 0
        with subprocess.Popen([
            find_ffmpeg(), "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
            "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast",
            "-threads", "4", str(path)
        ], stdin=subprocess.PIPE) as enc:
            for key in plan["clips"]:
                data = [takes[key][tag]["display"] for tag in tags]
                n = max(map(len, data))
                timeline.append(dict(key=key, start=count, frames=n, real=list(map(len, data))))
                for i in range(n):
                    publish(i, data, pans[key][i])
                    if warm:
                        for _ in range(30):
                            app.update()
                        vp.camera_path = "/World/Camera"
                        warm = False
                    for _ in range(5 if i == 0 else 1):
                        app.update()
                    for attempt in range(8):
                        image = _capture_viewport_rgb()
                        if image is not None and image.shape == (HEIGHT, WIDTH, 3):
                            break
                        app.update()
                    else:
                        raise RuntimeError("Cannot capture 1280 x 720 viewport")
                    raw = image.tobytes()
                    check.update(raw)
                    enc.stdin.write(raw)
                    count += 1
                print("RENDER", mode, key, n, count, flush=True)
        require(enc.returncode == 0, f"Encoder failed for {mode}")
        proof["movies"][mode] = dict(file=path.name, frames=count, timeline=timeline, tags=tags,
                                     sha256=digest(path), rgb_sha256=check.hexdigest())
    require(digest(args.review / "plan.json") == fingerprint, "Plan changed during rendering")
    save(args.render / "render.json", proof)


def main():
    parser = arguments()
    parser.add_argument("--check", action="store_true", help="Validate and calculate framing without Kit")
    args = parser.parse_args()
    plan, fingerprint, names, takes = inputs(args.review)
    camera, pans = camera_paths(names, takes)
    print("INPUTS", fingerprint, camera["focal_mm"], flush=True)
    if args.check:
        return
    args.render.mkdir(parents=True, exist_ok=False)
    (args.render / "pid.txt").write_text(str(os.getpid()))
    sys.path[:0] = [str(ROOT), str(ROOT / "source/pmx_prototype")]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": WIDTH, "height": HEIGHT, "renderer": "RaytracedLighting",
                         "anti_aliasing": 1, "extra_args": ["--/app/asyncRendering=false"]})
    status = 1
    try:
        record(app, args, (plan, fingerprint, names, takes, camera, pans))
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)


if __name__ == "__main__":
    main()
