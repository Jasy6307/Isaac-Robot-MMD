"""Build the standalone Anon U4.0 reference viewer, optionally attaching U3 trial results."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch

from src.kinematics import Kinematics
from src.motion_library import geometry
from src.robot import load


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def encode(a):
    return base64.b64encode(a.tobytes(order="C")).decode("ascii")


def poses(path, steps, fk, robot):
    with np.load(path, allow_pickle=False) as f:
        x = f["x"]
        contact = f["contact"]
        bones = f["bones"]
        dynamics = f.get("id_ok")
        collision = f.get("collision_mm")
    n = steps + 61
    if (x.shape != (n, 80) or not np.isfinite(x).all()
            or contact.shape != (n, 2) or not np.isin(contact, [False, True]).all()
            or bones.shape != (n, len(fk.names), 3) or not np.isfinite(bones).all()):
        raise ValueError(f"Bad reference arrays in {path}")
    a = torch.tensor(x, dtype=torch.float64)
    p, rot, _, _ = fk(a[:, :3], a[:, 3:12].reshape(-1, 3, 3), a[:, 12:15],
                      a[:, 15:18], a[:, 18:49], a[:, 49:])
    if not np.allclose(p.numpy(), bones, atol=1e-4):
        raise ValueError(f"Check H1 link order for {path}")
    _, _, sole, com = geometry(x)
    r = rot.numpy()

    def body(name, offset=None):
        i = fk.names.index(name)
        return bones[:, i] if offset is None else bones[:, i] + r[:, i] @ offset

    # Use head/hand mass centres and a small forward pointer for head orientation.
    head = body("head", robot["bodies"]["head"]["com"])
    points = [body("pelvis"), body("waist_pitch"), body("neck_pitch"), head,
              head + .09 * r[:, fk.names.index("head"), :, 0]]
    for side in ("left_", "right_"):
        points.extend(body(side + link) for link in (
            "hip_pitch", "knee_pitch", "ankle_roll", "shoulder_yaw", "elbow_flex", "wrist_deviation"))
        points.append(body(side + "hand", robot["bodies"][side + "hand"]["com"]))
    points.append(com)
    # 20 landmarks and the four corners of each sole, XYZ in metres.
    data = np.concatenate([np.stack(points, axis=1), sole.reshape(n, 8, 3)], axis=1)
    if not np.isfinite(data).all():
        raise ValueError(f"Bad geometry in {path}")
    details = dict(pose=encode(data.astype("<f4")), contact=encode(contact.astype("u1")))
    if dynamics is not None:
        if dynamics.shape != (steps-1,):
            raise ValueError(f"Unexpected inverse dynamics interval in {path}")
        details["unstable"] = (np.flatnonzero(~dynamics.astype(bool))+1).tolist()
    if collision is not None:
        if collision.shape != (steps+1,):
            raise ValueError(f"Unexpected collision interval in {path}")
        details["collision"] = np.flatnonzero(collision > 1).tolist()
    return details


def links(metrics, steps, key):
    if not metrics:
        return None
    m = metrics[key]
    if not (0 < m["steps"] <= m["planned"] == steps + 60):
        raise ValueError(f"Wrong U3 trial duration for {key}")
    trial = {k: m.get(k) for k in (
        "steps", "planned", "q_deg", "xy_m", "passed", "terminated", "fail", "video_start", "video")}
    if trial["video"]:
        name = trial["video"]
        if (Path(name).name != name or not name.lower().endswith(".mp4")
                or not isinstance(trial["video_start"], int) or trial["video_start"] < 0):
            raise ValueError(f"Invalid video reference for {key}")
    return trial


def build(refs, out, run=None):
    manifest = read_json(refs / "manifest.json")
    metrics = read_json(run / "result.json")["metrics"] if run else None
    if not manifest or (metrics is not None and set(metrics) != set(manifest)):
        raise ValueError("Reference and trial keys must agree")
    robot = load()
    fk = Kinematics(robot)
    clips = []
    for key, row in sorted(manifest.items()):
        steps = row["steps"]
        path = refs / f"{key}.npz"
        trial = metrics[key] if metrics else {}
        for source in (row, trial):
            if source.get("ref_hash") and hashlib.sha256(path.read_bytes()).hexdigest() != source["ref_hash"]:
                raise ValueError(f"Reference hash mismatch for {key}")
        url = row.get("url") or ""
        clips.append(dict(
            id=key, source=row["source"], name=row["name"], start=row["start"],
            group="CMU" if key.startswith("C") else "100STYLE", steps=steps,
            url=url if urlsplit(url).scheme in ("http", "https") else "",
            qa=row["qa"], trial=links(metrics, steps, key),
            **poses(path, steps, fk, robot)))
    template = (Path(__file__).parent / "src/u4_view.html").read_text(encoding="utf8")
    payload = json.dumps(clips, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    html = template.replace("/*CLIPS*/", payload.replace("<", "\\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf8")
    print("U4.0", len(clips), "references,", len(metrics or {}), "trials,", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    torch.set_num_threads(2)
    build(**vars(parser.parse_args()))
