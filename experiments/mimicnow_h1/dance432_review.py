"""Verify the three U4.3 dance replays and build an offline, frame-aligned viewer."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import torch

import dance432_video as movie
from dance432_render import archive, digest, inputs, keys, read, require, run, versions
from night import ROOT
from src.robot import load
from src.u41 import IDX


def check_evidence(folder, audit, proof):
    qa = read(archive / "reference_check.json")
    require(qa["passed"] and audit["reference_audit"] == digest(archive / "reference_check.json"),
            "Reference audit changed")
    for path, h in qa["inputs"].items():
        require(digest(ROOT / path) == h, path)
    require(audit["script"] == digest(Path(__file__).with_name("dance432_audit.py"))
            and audit["baseline_audit"] == digest(archive / "audit.json"), "Unexpected audit source")
    require(proof["audit"] == digest(folder / "audit.json") and
            proof["renders"] == digest(folder / "render/render.json") and
            proof["archived_renders"] == digest(archive / "render/render.json") and
            proof["script"] == digest(Path(movie.__file__)), "Stale videos")
    require(all(audit["runs"]["main"][v]["checkpoint"] == audit["checkpoint"] for v in versions),
            "All three controllers must share frozen U4.3 weights")
    movie.losses(folder)
    return qa


def check_videos(output, audit, proof):
    require(set(proof["videos"]) == set(movie.layouts), "Missing comparison layouts")
    videos = {}
    for mode, sides in movie.layouts.items():
        record = proof["videos"][mode]
        video = output / f"{movie.prefix}_{mode}.mp4"
        require(Path(record["file"]).resolve() == video.resolve() and digest(video) == record["sha256"],
                f"{mode} movie changed")
        require([c["key"] for c in record["timeline"]] == list(keys), f"{mode} song order")
        start = 0
        for cut in record["timeline"]:
            k = cut["key"]
            real = {tag: 180 if tag == "ref" else audit["runs"]["main"][tag]["items"][k]["steps"]
                    for tag in sides}
            n, repeat = (min(180, max(real.values()) + 12), 2) if mode == "slow" else (180, 1)
            require((start, n, repeat, real) == (cut["start"], cut["steps"], cut["repeat"], cut["real"]),
                    f"{k} {mode} timing mismatch")
            start += n * repeat
        require(start == record["frames"], f"{mode} total duration")
        videos[mode] = dict(name=video.name, parts=record["timeline"])
    return videos


def series(folder, audit, bank, qa):
    joints = [v["child"] for v in load()["joints"]]
    require(len(IDX) == 15 and all(any(t in joints[i] for t in ("waist", "hip", "knee", "ankle")) for i in IDX),
            "Lower body joint order")
    upper = [i for i in range(31) if i not in IDX]
    records, pools = [], {v: [] for v in versions}
    plans = audit["runs"]["main"]
    for key in keys:
        m = bank[key]
        require(qa["clips"][key]["reference_sha256"] == m["hash"], f"{key} changed after QA")
        with np.load(archive / "inputs" / (key + ".npz")) as data:
            x = data["x"]
        common = min(120, *(plans[tag]["items"][key]["steps"] for tag in versions))
        clip = dict(key=key, name=m["name"], source=[m["start"], m["end"]], common=common, items={})
        for tag in versions:
            path = (archive if tag == "U43" else folder) / tag / "main" / (key + ".pt")
            row = plans[tag]["items"][key]
            state, xy, q = movie.trajectory(path, x, row)
            tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (state[:, 4:6] ** 2).sum(1), -1, 1)))
            trace = torch.load(path, weights_only=True, map_location="cpu")
            sole = 100 * trace["sole"][:, 0, :, :, 2].amin(dim=-1).numpy()
            force = trace["contact"][:, 0, :, :, 2].mean(dim=1).numpy()
            values = np.column_stack([xy, q.mean(1), tilt, q[:, IDX].mean(1), q[:, upper].mean(1),
                                      state[:, 2] * 100, sole, force])
            require(values.shape == (row["steps"], 10) and np.isfinite(values).all(), f"{key} {tag} metrics")
            pools[tag].append(values[:common])
            clip["items"][tag] = dict(frames=values.astype(float).round(4).tolist(),
                                      shared_mean=values[:common].mean(0).tolist(),
                                      terminated=row["terminated"], passed=row["passed"],
                                      active_done=row["active_done"], fail=row["fail"])
        records.append(clip)
    averages = {tag: np.concatenate(parts).mean(0).tolist() for tag, parts in pools.items()}
    for tag, value in averages.items():
        expected = audit["paired"]["main"]["all"]["active"][tag]["pooled"]
        require(sum(c["common"] for c in records) == expected["steps"] and
                np.isclose(value[0], expected["xy_m"] * 100) and np.isclose(value[1], expected["q_deg"]),
                f"{tag} common-prefix scores disagree with audit")
    return records, averages


def build(folder=run, output=movie.media):
    audit, bank, _, _ = inputs(folder)
    proof = read(folder / "videos.json")
    qa = check_evidence(folder, audit, proof)
    videos = check_videos(output, audit, proof)
    records, averages = series(folder, audit, bank, qa)
    packet = dict(columns=["xy_cm", "q_deg", "tilt_deg", "waist_legs_deg", "arms_neck_deg", "height_cm",
                          "left_cm", "right_cm", "left_N", "right_N"], clips=records, averages=averages, videos=videos)
    template = Path(__file__).with_suffix(".html")
    html = template.read_text(encoding="utf8")
    require(html.count("/*DATA*/") == 1, "Template payload missing")
    html = html.replace("/*DATA*/", json.dumps(packet, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"))
    if shutil.which("node"):
        script, = re.findall(r"<script>(.*?)</script>", html, re.S)
        subprocess.run(["node", "--check"], input=script.encode("utf8"), check=True)
    page = output / (movie.prefix + ".html")
    require(not page.exists() and not (folder / "review.json").exists(), "Choose fresh review destinations")
    page.write_text(html, encoding="utf8")
    evidence = {file: digest(folder / file) for file in ("videos.json", "audit.json", "render/render.json")}
    evidence.update(template=digest(template), script=digest(Path(__file__)),
                    reference_check=digest(archive / "reference_check.json"),
                    archived_renders=digest(archive / "render/render.json"))
    review = dict(page=digest(page), data=packet, evidence=evidence)
    (folder / "review.json").write_text(json.dumps(review, indent=2, ensure_ascii=False, allow_nan=False),
                                          encoding="utf8")
    print("COMMON", sum(item["common"] for item in records), "steps", averages)
    print("PASS", page)


if __name__ == "__main__":
    build()
