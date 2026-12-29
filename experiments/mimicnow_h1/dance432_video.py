"""Silent 720p U4.3 / U4.3.1 / U4.3.2 replays with a common simulation clock."""
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import dance432_render as source
from dance432_render import archive, digest, keys, read, require, run, versions
from night import ROOT, find_ffmpeg
from u41_report import verify_movie


media = ROOT / "media/recordings"
prefix = "Anon_H1_U432_dance"
layouts = {"compare": versions, "reference": ("ref", "U432"), "slow": versions}
names = {"ref": "修复参考", "U43": "U4.3", "U431": "U4.3.1", "U432": "U4.3.2"}
palette = {"ref": "#b5d9ed", "U43": "#b3bfff", "U431": "#ffca83", "U432": "#66e4ca"}
ff = find_ffmpeg()


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyh" + ("bd" if bold else "") + ".ttc", size)


def losses(folder):
    """Bind each reused frame stream to the exact audit and renderer that created it."""
    records = {}
    for root, script, tags in ((archive, "dance43_render.py", ("ref", "U43")),
                               (folder, "dance432_render.py", versions[1:])):
        record = read(root / "render/render.json")
        require(record["script"] == digest(Path(__file__).with_name(script)), f"Renderer changed: {script}")
        require(record["audit"] == digest(root / "audit.json"), f"Stale frame archive: {root}")
        for key in keys:
            for tag in tags:
                meta = record["clips"][key][tag]
                require(meta["name"] == f"{key}_{tag}.mkv", f"Unexpected frame source for {key} {tag}")
                records[key, tag] = (root / "render" / meta["name"], meta)
    return records


def decode(path, record):
    require(digest(path) == record["sha256"], f"Lossless archive changed: {path}")
    raw = subprocess.run([ff, "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
                          "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                         check=True, capture_output=True).stdout
    require(hashlib.sha256(raw).hexdigest() == record["rgb_sha256"], f"RGB mismatch: {path}")
    return np.frombuffer(raw, np.uint8).reshape(record["count"], 640, 640, 3)


def trajectory(path, x, row):
    require(digest(path) == row["sha256"], f"Changed rollout: {path}")
    tr = torch.load(path, weights_only=True, map_location="cpu")
    state = tr["s1"][:, 0].numpy()
    require(len(state) == row["steps"] and np.isfinite(state).all() and not tr["term"][:-1].any()
            and bool(tr["term"][-1]) == row["terminated"], f"Rollout boundaries: {path}")
    target = x[1:len(state)+1]
    xy = np.linalg.norm(state[:, :2] - target[:, :2], axis=1) * 100
    angles = np.rad2deg(abs(state[:, 13:44] - target[:, 18:49]))
    require(np.isclose(xy.mean(), row["xy_m"] * 100) and np.isclose(angles.mean(), row["q_deg"]),
            f"Tracking errors disagree with audit: {path}")
    return state, xy, angles


def window(poses):
    """Keep a single fixed horizontal view for all three versions, even on wide steps."""
    bounds = {}
    for tag, p in poses.items():
        dx, dy = p[..., 0], p[..., 1]
        distance = np.hypot(16, 6)
        horiz = (16 * dx + 6 * dy) / distance
        depth = distance + (16 * dy - 6 * dx) / distance
        pixel = 320 + 640 * 228 / 36 * horiz / depth
        bounds[tag] = dict(lo=float(pixel.min()), hi=float(pixel.max()))
    lo, hi = min(b["lo"] for b in bounds.values()), max(b["hi"] for b in bounds.values())
    width = min(640, max(426, int(np.ceil(hi - lo + 80))))
    start = int(np.clip(round((lo + hi - width) / 2), 0, 640 - width))
    return dict(left=start, width=width, bounds=bounds, margin=min(lo - start, start + width - hi))


def tracks_for(folder, key, audit, records):
    with np.load(archive / "inputs" / (key + ".npz")) as z:
        x = z["x"]
    require(x.shape == (181, 80), f"{key} reference length")
    tracks = {"ref": dict(pixels=decode(*records[key, "ref"]))}
    require(len(tracks["ref"]["pixels"]) == 180, f"{key} reference frame count")
    for tag in versions:
        row = audit["runs"]["main"][tag]["items"][key]
        path = (archive if tag == "U43" else folder) / tag / "main" / (key + ".pt")
        _, xy, q = trajectory(path, x, row)
        footage = decode(*records[key, tag])
        require(len(footage) == len(xy), f"{key} {tag} measured frame count")
        tracks[tag] = dict(pixels=footage, xy=xy, q=q.mean(1),
                           terminated=row["terminated"], passed=row["passed"])
    return tracks


def frame(key, name, tracks, crop, step, mode):
    sides = layouts[mode]
    im = Image.new("RGB", (1280, 720), "#101b2c")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((18, 8, 81, 41), 6, fill="#29405a")
    d.text((49, 24), key, font=font(20, True), fill="white", anchor="mm")
    d.text((98, 24), name, font=font(24, True), fill="white", anchor="lm")
    phase = "舞段" if step <= 120 else "末帧保持"
    speed = "0.5×" if mode == "slow" else "1×"
    d.text((640, 24), f"{speed}    /    {phase}    {step/30:.2f} s", font=font(20, True), anchor="mm", fill="#bedfe8")
    d.text((1258, 24), "ANON H1   /   Isaac Sim    120 · 30 Hz", font=font(17), anchor="rm", fill="#c6d4e7")
    for i, tag in enumerate(sides):
        left, right = round(i * 1280 / len(sides)), round((i+1) * 1280 / len(sides))
        center = (left + right) // 2
        width = right - left
        track = tracks[tag]
        n = len(track["pixels"])
        j = min(step, n) - 1
        stopped = step > n
        terminal = track.get("terminated") and step >= n
        tint = palette[tag]
        status = f"{step}/180 步" if tag != "ref" else "动作 4 s  +  保持 2 s"
        if terminal:
            status = "已终止 · 定格" if stopped else "终止帧"
        elif tag != "ref" and step == 180:
            status = "完成 · 通过" if track["passed"] else "完成 · 未达标"
        d.rectangle((left, 49, right-1, 84), fill="#1a2c43")
        d.text((left+21, 65), names[tag], font=font(21, True), anchor="lm", fill=tint)
        d.text((right-21, 65), status, font=font(18, True), anchor="rm", fill="#ffab94" if terminal else "#d5e1f2")
        d.rectangle((left, 82, right-1, 85), fill=tint)
        start, size = (crop["left"], crop["width"]) if len(sides) == 3 else (0, 640)
        rgb = track["pixels"][j, 44:584, start:start+size]
        shot = Image.fromarray(rgb)
        if size > width:
            shot = shot.resize((width, round(540 * width / size)), Image.Resampling.BILINEAR)
        im.paste(shot, (center - shot.width // 2, 86 + (540 - shot.height) // 2))
        if i:
            d.line((left, 49, left, 719), fill="#4d607d")
        a, b = left+22, right-22
        d.rectangle((a, 641, b, 646), fill="#364765")
        d.rectangle((a, 641, round(a + (b-a) * (j+1) / 180), 646), fill="#ff977d" if terminal else tint)
        split = round(a + (b-a) * 120 / 180)
        d.line((split, 638, split, 649), fill="white", width=2)
        desc = "参考" if tag == "ref" else "实测"
        d.text((a, 665), f"{desc}   {j+1:03d} / 180 步", font=font(18, True), fill="#e1edff", anchor="lm")
        d.text((b, 665), f"{(j+1)/30:.2f} s", font=font(18, True), anchor="rm", fill="#ffab94" if terminal else tint)
        if tag == "ref":
            line = "修复后的重定向目标 · 不计入策略成绩"
        else:
            line = ("终止帧" if terminal else "当前帧") + f"    关节 {track['q'][j]:.1f}°    骨盆偏差 {track['xy'][j]:.1f} cm"
        d.text((center, 696), line, font=font(16), anchor="mm", fill="#c4d4e8")
    return im


def compose(folder=run, output=media):
    audit, bank, _, poses = source.inputs(folder)
    records = losses(folder)
    proof = dict(audit=digest(folder / "audit.json"), renders=digest(folder / "render/render.json"),
                 archived_renders=digest(archive / "render/render.json"), script=digest(Path(__file__)),
                 videos={}, pixels={})
    paths = {k: output / f"{prefix}_{k}.mp4" for k in layouts}
    require(not any(p.exists() for p in paths.values()) and not (folder / "videos.json").exists(),
            "Choose fresh destinations for the comparison videos")
    output.mkdir(parents=True, exist_ok=True)
    counters = dict.fromkeys(layouts, 0)
    timelines, samples, enc = {}, {}, {}
    with ExitStack() as stack:
        for mode, path in paths.items():
            timelines[mode], samples[mode] = [], []
            enc[mode] = stack.enter_context(subprocess.Popen([
                ff, "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "30",
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE))
        for key in keys:
            tracks = tracks_for(folder, key, audit, records)
            crop = proof["pixels"][key] = window(poses[key])
            print("COMPOSE", key, crop, flush=True)
            for mode, sides in layouts.items():
                real = {v: len(tracks[v]["pixels"]) for v in sides}
                slow = mode == "slow"
                limit, repeat = (min(180, max(real.values()) + 12), 2) if slow else (180, 1)
                start = counters[mode]
                timelines[mode].append(dict(key=key, start=start, steps=limit, repeat=repeat, real=real))
                hits = (min(10, limit // 3), min(limit-1, max(11, real["U432"])), limit)
                samples[mode].extend(start + (i-1) * repeat for i in hits)
                for step in range(1, limit + 1):
                    raw = frame(key, bank[key]["name"], tracks, crop, step, mode).tobytes()
                    enc[mode].stdin.write(raw * repeat)
                    counters[mode] += repeat
            del tracks
    for mode, path in paths.items():
        require(enc[mode].returncode == 0, f"Encoding failed: {mode}")
        sheets = verify_movie(path, counters[mode], samples[mode], folder, mode)
        proof["videos"][mode] = dict(file=str(path), frames=counters[mode], sha256=digest(path),
                                    samples=samples[mode], sheets=sheets, timeline=timelines[mode])
        print("VERIFIED", path, counters[mode], flush=True)
    require(proof["audit"] == digest(folder / "audit.json"), "Audit changed during composition")
    (folder / "videos.json").write_text(json.dumps(proof, indent=2), encoding="utf8")


if __name__ == "__main__":
    compose()
