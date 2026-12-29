"""Build the offline U4.1 development / held-out viewer after evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from night import ROOT, RUNS
from src.kinematics import Kinematics
from src.motion_library import digest
from src.robot import load
from u4_view import links, poses, read_json


SPLITS = {"dev": ("开发集", "CS", 30, "refs_sha256"),
          "new": ("新动作", "DN", 12, "blind_sha256")}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in (
        ("refs", RUNS / "U41refs"), ("blind", RUNS / "U41blind"),
        ("run", RUNS / "U41eval"), ("old-refs", RUNS / "U4refs"),
        ("old-run", RUNS / "U4eval"), ("out", ROOT / "media/recordings/Anon_H1_U41.html"),
    ):
        parser.add_argument("--" + flag, type=Path, default=default)
    return parser


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evaluate_files(run):
    result = read_json(run / "result.json")
    require(digest(Path(result["checkpoint"])) == result["sha256"], f"Checkpoint mismatch in {run}")
    return result


def history(args, keys):
    old = evaluate_files(args.old_run)
    manifest = args.old_refs / "manifest.json"
    require(old["refs_sha256"] == digest(manifest), "U3 reference manifest mismatch")
    rows = read_json(manifest)
    require(set(keys) == set(rows) == set(old["metrics"]), "U3 development IDs changed")
    return old, rows


def outcome(trial, baseline):
    if baseline["passed"]:
        return "retained" if trial["passed"] else "regressed"
    return "fixed" if trial["passed"] else "unresolved"


def compare(args, key, row, trial, old, before):
    path = args.old_refs / (key + ".npz")
    u3 = old["metrics"][key]
    require(digest(path) == before["ref_hash"] == u3["ref_hash"], f"{key} U3 reference mismatch")
    baseline = links(old["metrics"], before["steps"], key)
    # Metadata and derived QA arrays can change without changing the tracking task.
    with np.load(path) as a, np.load(args.refs / (key + ".npz")) as b:
        same = (all(before[f] == row[f] for f in ("source", "start", "steps"))
                and all(np.array_equal(a[f], b[f]) for f in ("x", "contact")))
    return dict(u3=baseline, same_reference=same,
                change=outcome(trial, u3) if same else "changed",
                now_passed=trial["passed"] and not u3["passed"])


def load_controls(args, result, split, keys):
    path = args.run / "controls.json"
    if not path.exists():
        return None
    controls = read_json(path)
    old = evaluate_files(args.old_run)
    require(controls["sha256"] == result["sha256"] and controls["original_sha256"] == old["sha256"],
            "Control checkpoint mismatch")
    scores = controls["metrics"]
    suffix = "repaired" if split == "dev" else "new"
    for version in ("U3", "U41"):
        tag = f"{version}_{suffix}"
        require(sorted(scores[tag]) == keys and controls["passed"][tag] ==
                sum(m["passed"] for m in scores[tag].values()), f"{tag} control summary mismatch")
    require(scores["U41_" + suffix] == {k: result["metrics"][k] for k in keys},
            f"{split} control and trial scores disagree")
    if split == "dev":
        require(scores["U3_original"] == old["metrics"], "U3 control and historical scores disagree")
        edited = {k for k in keys if scores["U3_original"][k]["ref_hash"] != result["metrics"][k]["ref_hash"]}
        require(set(controls["edited"]) == edited, "Control reference changes disagree")
    return scores


def add_controls(clip, controls, split):
    key = clip["id"]
    suffix = "repaired" if split == "dev" else "new"
    same = controls["U3_" + suffix]
    target = controls["U41_" + suffix][key]
    require(same[key]["label"] == key and same[key]["ref_hash"] == target["ref_hash"],
            f"{key} U3 control uses a different reference")
    clip["u3_same"] = links(same, clip["steps"], key)
    clip["control_change"] = outcome(clip["trial"], clip["u3_same"])
    if split == "dev":
        original = controls["U41_original"]
        old = controls["U3_original"][key]
        require(original[key]["label"] == key and original[key]["ref_hash"] == old["ref_hash"],
                f"{key} U4.1 control uses a different historical reference")
        clip["u41_original"] = links(original, old["active_steps"], key)


def read_split(args, result, split):
    label, prefixes, count, field = SPLITS[split]
    refs = args.refs if split == "dev" else args.blind
    manifest = refs / "manifest.json"
    require(result[field] == digest(manifest), f"{split} manifest mismatch")
    rows = read_json(manifest)
    keys = sorted(rows)
    metrics = result["metrics"]
    require(len(keys) == count and keys == sorted(k for k in metrics if k[0] in prefixes),
            f"{split} clip IDs or count mismatch")
    if split == "dev":
        old, before = history(args, keys)
    controls = load_controls(args, result, split, keys)
    clips, offset = [], 0
    for key in keys:
        row, m = rows[key], metrics[key]
        path = refs / (key + ".npz")
        require(digest(path) == row["ref_hash"] == m["ref_hash"], f"{key} reference mismatch")
        require(m["label"] == key and m["active_steps"] == row["steps"], f"{key} label or length mismatch")
        trial = links(metrics, row["steps"], key)
        require(trial["video"] == f"Anon_H1_U41_{split}.mp4" and trial["video_start"] == offset,
                f"{key} video or offset mismatch")
        require((trial["terminated"] or trial["steps"] == trial["planned"])
                and (not trial["passed"] or not trial["terminated"]), f"{key} invalid termination")
        offset += trial["planned"]
        clip = dict(id=key, split=label, name=row["name"], source=row["source"], start=row["start"],
                    group="CMU" if key[0] in "CD" else "100STYLE", steps=row["steps"],
                    qa=row["qa"], trial=trial)
        if split == "dev":
            clip.update(compare(args, key, row, trial, old, before[key]))
        if controls is not None:
            add_controls(clip, controls, split)
        clips.append(clip)
    return refs, rows, clips


def template():
    """Reuse the local player while keeping the U4.0 template and build unchanged."""
    text = (Path(__file__).parent / "src/u4_view.html").read_text(encoding="utf8")
    text = text.replace("U4.0", "U4.1").replace("U3", "U4.1")

    def replace(anchor, value):
        nonlocal text
        require(text.count(anchor) == 1, f"U4 player template changed at {anchor[:50]}")
        text = text.replace(anchor, value)

    replace(">CMU</button>", ">开发集</button>")
    replace(">100STYLE</button>", ">新动作</button>")
    replace("m.group===group", "m.split===group")
    replace('set("subtitle",m.group', 'set("subtitle",m.split+"　·　"+m.group')
    replace('U4.1 提前终止</option>', '''U4.1 提前终止</option>
    <option value="fixed">同参考 · 新通过</option>
    <option value="regressed">同参考 · 回退</option>
    <option value="changed">开发集 · 参考有变</option>
    <option value="now">历史未过 · 本次通过</option>''')
    replace('(flag==="term"&&m.trial?.terminated)',
            '''(flag==="term"&&m.trial?.terminated)||flag===(m.control_change||m.change)||
   (flag==="changed"&&m.change==="changed")||(flag==="now"&&m.now_passed)''')
    replace(text[text.index("const allTrials="):text.index('let group="全部"')], '''
set("overview",["开发集","新动作"].map(name=>{
 const rows=all.filter(m=>m.split===name)
 const count=field=>rows.filter(m=>m[field].passed).length+" / "+rows.length
 return rows.every(m=>m.u3_same)
  ? name+"通过　U4.1 "+count("trial")+"　同参考 U3 "+count("u3_same")
  : name+"通过 "+count("trial")
}).join("　　　"))
''')
    replace('<p id="fail" class="warn"></p>', '''<p id="fail" class="warn"></p>
   <div id="history" hidden>
    <div class="row between"><h3 id="oldTitle"></h3><b id="oldVerdict"></b></div>
    <dl id="oldMetrics"></dl>
    <p id="change" class="small"></p>
    <details id="previous" hidden>
     <summary class="small" id="historical"></summary>
     <dl id="pastMetrics"></dl>
    </details>
   </div>''')
    replace("在新标签页观看此段 ↗", "观看 U4.1 实测片段 ↗")
    replace("</style>", '''#history{margin:10px 0;padding-top:9px;border-top:1px dotted #41536b}
#history dl{margin:5px 0;gap:2px}
#history summary{cursor:pointer;color:#bfd1ea;margin-top:6px}
#history details[hidden]{display:none}
.details .pad{padding-block:10px}
.details dl{gap:4px;margin-top:7px}
</style>''')
    replace(' const q=m.qa,t=m.trial', '''
 const q=m.qa,t=m.trial,old=m.u3_same||m.u3
 $("history").hidden=!old
 if(old){
  const verdict=v=>v.passed?"通过":v.terminated?"提前终止":"未通过"
  const errors=v=>fmt(v.q_deg,"°")+" / "+fmt(v.xy_m*100," cm")
  const changed=m.u3_same&&m.u3&&!m.same_reference
  set("oldTitle",m.u3_same?(m.same_reference?"U3 同参考 · 历史":"U3 同参考"):"U3 历史")
  $("oldVerdict").className=old.passed?"good":"bad"
  set("oldVerdict",verdict(old))
  metrics("oldMetrics",[
   ["实测 / 计划",old.steps+" / "+old.planned+" 帧"],
   ["关节 / 水平",errors(old)]
  ])
  const status=m.control_change||m.change
  const notes={fixed:m.u3?"同一参考 · 已修复":"仅 U4.1 通过",retained:"同一参考 · 均通过",
   unresolved:"同一参考 · 仍未通过",regressed:"同一参考 · 回退",
   changed:(m.now_passed?"本次通过。":"")+"参考已变，历史分数仅供参考。"}
  set("change",notes[status])
  $("change").className="small "+({fixed:"good",regressed:"bad",changed:"warn"}[status]||"")
  $("previous").hidden=!changed
  if(changed){
   set("historical","旧参考 · U3 历史"+verdict(m.u3)+" "+m.u3.steps+"/"+m.u3.planned)
   metrics("pastMetrics",[
    ["U3 误差",errors(m.u3)],
    ["U4.1 "+verdict(m.u41_original),m.u41_original.steps+" / "+m.u41_original.planned+" 帧"],
    ["U4.1 误差",errors(m.u41_original)]
   ])
  }
 }''')
    return text


def build(args, clips=None):
    if clips is None:
        result = evaluate_files(args.run)
        clips = [c for s in SPLITS for c in read_split(args, result, s)[2]]
        require(len(clips) == len(result["metrics"]), "Unexpected trial IDs")
    robot = load()
    fk = Kinematics(robot)
    for clip in clips:
        refs = args.refs if "u3" in clip else args.blind
        clip.update(poses(refs / (clip["id"] + ".npz"), clip["steps"], fk, robot))
    payload = json.dumps(clips, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = template().replace("/*CLIPS*/", payload.replace("<", "\\u003c"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf8")
    print("U4.1", len(clips), "trials,", args.out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    build(arguments().parse_args())
