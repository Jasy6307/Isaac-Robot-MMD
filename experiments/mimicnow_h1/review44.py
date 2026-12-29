"""Build a local U4.4 comparison page with only the measured samples of each take."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from render44 import MODES, digest, ended, inputs, read, require, save
import video44


def bundle(args):
    plan, fingerprint, _, takes = inputs(args.review)
    proof = read(args.render / "videos.json")
    require(proof["script"] == digest(Path(video44.__file__)) and proof["plan"] == fingerprint
            and proof["render"] == digest(args.render / "render.json"), "Stale video audit")
    evidence = video44.validate_source(args.render, fingerprint, plan)
    videos = {}
    for mode in MODES:
        video = args.media / f"{video44.PREFIX}_{mode}.mp4"
        item = proof["videos"][mode]
        require(Path(item["file"]).resolve() == video.resolve() and item["sha256"] == digest(video),
                f"{mode} final video changed")
        require(item["tags"] == plan["layouts"][mode] and item["fps"] == 30 and
                item["rgb_sha256"] == evidence["movies"][mode]["rgb_sha256"], f"{mode} render mismatch")
        require([x["key"] for x in item["timeline"]] == plan["clips"], f"{mode} order mismatch")
        offset = 0
        for cut in item["timeline"]:
            rows = [plan["items"][tag][cut["key"]] for tag in item["tags"]]
            require((cut["start"], cut["steps"], cut["real"]) ==
                    (offset, rows[0]["planned"], [m["steps"] for m in rows]), f"{mode} {cut['key']} duration")
            offset += cut["steps"]
        require(offset == item["frames"], f"{mode} length mismatch")
        videos[mode] = dict(name=video.name, parts=item["timeline"], tags=item["tags"])
    clips = []
    for key in plan["clips"]:
        items, origins = {}, []
        for tag, t in takes[key].items():
            m = t["row"]
            with np.load(args.review / tag / (key + ".npz")) as src:
                if "origin" in src:
                    origins.append(src["origin"])
            # Preserve threshold decisions before rounding values to display precision.
            force = t["force"]
            frames = np.column_stack((t["xy"] * 100, t["q"], force, force > 5))
            items[tag] = dict(frames=frames.astype(float).round(5).tolist(), passed=m["passed"],
                              fail=m["fail"], terminated=ended(m), verdict=video44.verdict(m),
                              q_deg=m["q_deg"], xy_cm=100*m["xy_m"])
        if origins:
            require(len(origins) == len(items) and all(np.array_equal(o, origins[0]) for o in origins),
                    f"{key} different simulation origins")
        clips.append(dict(key=key, name=plan["names"][key], items=items))
    return dict(columns=["xy_cm", "q_deg", "left_N", "right_N", "loaded_left", "loaded_right"],
                clips=clips, videos=videos, colors=video44.COLORS, schemes=video44.SCHEMES)


def build(args):
    packet = bundle(args)
    template = Path(__file__).with_suffix(".html")
    html = template.read_text(encoding="utf8")
    require(html.count("/*DATA*/") == 1, "Missing template marker")
    payload = json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = html.replace("/*DATA*/", payload.replace("<", "\\u003c"))
    if shutil.which("node"):
        script, = re.findall(r"<script>(.*?)</script>", html, re.S)
        subprocess.run(["node", "--check"], input=script.encode("utf8"), check=True)
    page = args.media / f"{video44.PREFIX}.html"
    require(not page.exists() and not (args.render / "review.json").exists(), "Choose a new page destination")
    with page.open("x", encoding="utf8") as f:
        f.write(html)
    save(args.render / "review.json", dict(page=digest(page), script=digest(Path(__file__)),
         template=digest(template), plan=digest(args.review / "plan.json"),
         videos=digest(args.render / "videos.json"), data=packet))
    print("VERIFIED", page)


if __name__ == "__main__":
    build(video44.arguments().parse_args())
