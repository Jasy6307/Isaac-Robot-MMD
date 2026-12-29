"""Compose two measured-only U4.4 comparison videos and verify every decoded frame and PTS."""
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import render44
from render44 import MEDIA, MODES, digest, ended, inputs, read, require, save
from night import find_ffmpeg
from u41_report import verify_movie


PREFIX = "Anon_H1_U44"
SCHEMES = {"A": "仅新动作", "B": "混合采样", "C": "混合＋冻结教师", "D": "混合＋教师＋退化复习"}
TITLES = {"forget": "防遗忘对比", "size": "模型扩容对比"}
COLORS = ("#aec4ff", "#ffcb8a", "#65e6ca")
CUTS = (0, 427, 853, 1280)
FF = find_ffmpeg()


def label(tag):
    return "U4.3   原始策略" if tag == "U43" else f"{tag[0]} · {tag[1]}   {SCHEMES[tag[0]]}"


def verdict(row):
    return "提前终止" if ended(row) else "通过" if row["passed"] else "未达标"


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/msyh" + ("bd" if bold else "") + ".ttc", size)


def fit(draw, pos, width, text, size, color="white", anchor="lm", bold=True):
    while size > 10 and draw.textlength(text, font(size, bold)) > width:
        size -= 1
    require(draw.textlength(text, font(size, bold)) <= width, f"Label too long: {text}")
    draw.text(pos, text, font=font(size, bold), fill=color, anchor=anchor)


def card(mode, key, name, tags, rows, planned):
    im = Image.new("RGB", (1280, 720), "#101b2b")
    d = ImageDraw.Draw(im)
    fit(d, (20, 24), 466, f"{key}    {name}", 23)
    fit(d, (1260, 24), 408, "U4.4   /   " + TITLES[mode] + "    ·    单次实测   120 / 30 Hz",
        17, "#c7d6eb", "rm", False)
    for i, (tag, t) in enumerate(zip(tags, rows)):
        a, b = CUTS[i:i+2]
        d.rectangle((a, 47, b-1, 85), fill="#1b2b43")
        d.rectangle((a, 83, b-1, 85), fill=COLORS[i])
        title = label(tag)
        if mode == "forget" and i == 2 and tag == tags[1]:
            title += "（同中列）"
        fit(d, (a+18, 64), b-a-133, title, 19, COLORS[i])
        row = t["row"]
        color = "#8bf1cc" if row["passed"] else "#ffad9b"
        fit(d, (b-18, 64), 92, verdict(row), 18, color, "rm")
        d.rectangle((a+16, 626, b-16, 631), fill="#36465e")
        boundary = round(a+16 + (b-a-32) * (planned-60) / planned)
        d.line((boundary, 623, boundary, 634), fill="#fdf7de", width=2)
    return im


def overlay(base, shown, step, rows, planned):
    im = base.copy()
    d = ImageDraw.Draw(im)
    phase = "动作" if step <= planned-60 else "末帧保持"
    d.text((640, 24), f"{phase}    {step/30:.2f} / {planned/30:.2f} s",
           font=font(19, True), fill="#d6f0f1", anchor="mm")
    for i, (rgb, t) in enumerate(zip(shown, rows)):
        a, b = CUTS[i:i+2]
        n = t["row"]["steps"]
        stopped = step > n
        terminal = ended(t["row"]) and step == n
        color = "#ffab96" if stopped or terminal else COLORS[i]
        im.paste(Image.fromarray(rgb), (a, 86))
        if i:
            d.line((a, 47, a, 719), fill="#526680")
        d.rectangle((a+16, 626, round(a+16 + (b-a-32) * min(step, n) / planned), 631), fill=color)
        d.text((a+17, 650), f"实测  {min(step,n):03d} / {planned} 步", font=font(17, True), fill="white", anchor="lm")
        if stopped:
            d.rounded_rectangle((a+12, 98, a+170, 130), 7, fill="#57313b")
            d.text((a+91, 113), "已终止 · 定格", font=font(19, True), fill="#ffdccb", anchor="mm")
            d.text((b-17, 650), f"终止于 {n/30:.2f} s", font=font(17, True), fill=color, anchor="rm")
            d.text(((a+b)//2, 688), "终止后无实测数据", font=font(18), fill="#ffc3b6", anchor="mm")
            continue
        j = step-1
        status = ("终止帧   " if terminal else "") + f"骨盆偏差 {100*t['xy'][j]:.1f} cm"
        fit(d, (b-17, 650), 211, status, 17, color, "rm")
        for side, force in enumerate(t["force"][j]):
            foot = ("左", "右")[side] + ("脚承重" if force > 5 else "脚未承重")
            x = a + 17 + 121*side
            d.rounded_rectangle((x, 671, x+108, 705), 6, fill="#22464a" if force > 5 else "#243146")
            d.text((x+54, 687), foot, font=font(16), fill="#90f1d8" if force > 5 else "#b5c4d6", anchor="mm")
        d.text((b-17, 687), f"关节 {t['q'][j]:.1f}°", font=font(17), fill="#d5e1f1", anchor="rm")
    return im


def validate_source(folder, fingerprint, plan):
    evidence = read(folder / "render.json")
    require(evidence["plan"] == fingerprint and evidence["script"] == digest(Path(render44.__file__)),
            "Inputs or render script changed")
    require(set(evidence["movies"]) == set(MODES), "Expected both films")
    for mode, source in evidence["movies"].items():
        path = folder / f"{mode}.mkv"
        require(path.name == source["file"] and digest(path) == source["sha256"], f"{mode} RGB archive mismatch")
        tags = plan["layouts"][mode]
        require(source["tags"] == tags and [x["key"] for x in source["timeline"]] == plan["clips"],
                f"{mode} wrong columns or motion order")
        offset = 0
        for cut in source["timeline"]:
            real = [plan["items"][tag][cut["key"]]["steps"] for tag in tags]
            require((offset, max(real), real) == (cut["start"], cut["frames"], cut["real"]),
                    f"{mode} inconsistent rendered duration")
            offset += max(real)
        require(offset == source["frames"], f"{mode} raw frame count mismatch")
    return evidence


def encode(mode, plan, takes, source, folder, dest):
    tags = source["tags"]
    total, count = 0, 0
    timeline, samples = [], []
    check = hashlib.sha256()
    decoder = [FF, "-v", "error", "-xerror", "-i", str(folder / source["file"]), "-map", "0:v:0",
               "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    encoder = [FF, "-v", "error", "-n", "-f", "rawvideo", "-s", "1280x720", "-pix_fmt", "rgb24", "-r", "30",
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "5", "-preset", "veryfast",
               "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    with subprocess.Popen(decoder, stdout=subprocess.PIPE) as dec, subprocess.Popen(encoder, stdin=subprocess.PIPE) as enc:
        for cut in source["timeline"]:
            key = cut["key"]
            rows = [takes[key][tag] for tag in tags]
            planned = rows[0]["row"]["planned"]
            base = card(mode, key, plan["names"][key], tags, rows, planned)
            shown = [None] * 3
            timeline.append(dict(key=key, start=total, steps=planned, real=cut["real"]))
            middle = max(2, min(planned-1, min(cut["real"])+1, planned-60))
            samples.extend([total, total+middle-1, total+planned-1])
            require(cut["start"] == count, f"{key} unexpected source frame")
            for step in range(1, planned+1):
                if step <= cut["frames"]:
                    raw = dec.stdout.read(1280 * 720 * 3)
                    require(len(raw) == 1280 * 720 * 3, f"{mode} {key} missing frame {step}")
                    check.update(raw)
                    count += 1
                    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(720, 1280, 3)
                    for i, n in enumerate(cut["real"]):
                        # Reuse the final *image* after termination, even while the floor pan continues.
                        if step <= n:
                            shown[i] = rgb[86:615, CUTS[i]:CUTS[i+1]].copy()
                enc.stdin.write(overlay(base, shown, step, rows, planned).tobytes())
                total += 1
            print("COMPOSE", mode, key, total, flush=True)
        require(not dec.stdout.read(1), "Unexpected extra RGB frames")
    require(dec.returncode == enc.returncode == 0 and count == source["frames"]
            and check.hexdigest() == source["rgb_sha256"], f"{mode} frame verification failed")
    sheets = verify_movie(dest, total, samples, folder, mode)
    return dict(frames=total, fps=30, sha256=digest(dest), samples=samples, sheets=sheets,
                tags=tags, timeline=timeline, raw_frames=count, rgb_sha256=check.hexdigest())


def arguments():
    parser = render44.arguments()
    parser.add_argument("--media", type=Path, default=MEDIA)
    return parser


def compose(args):
    plan, fingerprint, _, takes = inputs(args.review)
    evidence = validate_source(args.render, fingerprint, plan)
    args.media.mkdir(parents=True, exist_ok=True)
    outputs = {k: args.media / f"{PREFIX}_{k}.mp4" for k in MODES}
    pending = {k: args.render / f"pending_{k}.mp4" for k in MODES}
    require(not any(p.exists() for p in (*outputs.values(), *pending.values(), args.render / "videos.json")),
            "Choose fresh destinations for U4.4 films")
    proof = dict(script=digest(Path(__file__)), plan=fingerprint, render=digest(args.render / "render.json"), videos={})
    for mode in MODES:
        result = encode(mode, plan, takes, evidence["movies"][mode], args.render, pending[mode])
        result["file"] = str(outputs[mode].resolve())
        proof["videos"][mode] = result
    require(fingerprint == digest(args.review / "plan.json"), "Plan changed during encoding")
    for mode in MODES:
        pending[mode].rename(outputs[mode])
        print("VERIFIED", outputs[mode], proof["videos"][mode]["frames"], flush=True)
    save(args.render / "videos.json", proof)


if __name__ == "__main__":
    compose(arguments().parse_args())
