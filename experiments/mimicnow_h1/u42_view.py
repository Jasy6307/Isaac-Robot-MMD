"""Build the U4.2 offline H1 browser with same-reference U4.1 scores."""
import argparse
import json
import math
from pathlib import Path

import torch

from night import ROOT, RUNS
from src.kinematics import Kinematics
from src.motion_library import digest
from src.robot import load
from u4_view import encode, links, poses, read_json
from u41_view import evaluate_files, outcome, require


SPLITS = {"dev": ("开发集", "CSDN", "refs_sha256"), "new": ("新动作", "EP", "blind_sha256")}
REPAIRED = {"D01", "D05", "D06"}
DIAGNOSTICS = ("close_contact_mps", "target_clear_foot_frames", "actual_clear_in_swing",
               "brake_mps", "brake_frames", "swing_height_mae_m", "target_stance_foot_frames", "loaded_in_stance")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("refs", RUNS / "U42smooth"), ("blind", RUNS / "U42blind"),
        ("run", RUNS / "U42eval"), ("out", ROOT / "media/recordings/Anon_H1_U42.html"),
    ):
        parser.add_argument("--" + name, type=Path, default=default)
    return parser


def keys(split):
    return [f"{g}{i:02d}" for g in SPLITS[split][1] for i in range(1, 16 if g in "CS" else 7)]


def evaluations(run):
    result = evaluate_files(run)
    old = read_json(run / "baseline.json")
    require(digest(Path(old["checkpoint"])) == old["sha256"], "U4.1 checkpoint mismatch")
    expected = set(keys("dev") + keys("new"))
    require(set(result["metrics"]) == set(old["metrics"]) == expected, "Expected two sets of 54 trials")
    return result, old


def score(data, key, row):
    m = data["metrics"][key]
    require(m["label"] == key and m["active_steps"] == row["steps"] and m["ref_hash"] == row["ref_hash"],
            f"{key} trial uses a different reference")
    trial = links(data["metrics"], row["steps"], key)
    require((trial["terminated"] or trial["steps"] == trial["planned"])
            and (not trial["passed"] or not trial["terminated"]), f"{key} invalid rollout length")
    for name in DIAGNOSTICS:
        value = m[name]
        require((value is None and name.endswith(("_mps", "_mae_m"))) or
                (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0),
                f"{key} invalid {name}")
        trial[name] = value
    require(trial["actual_clear_in_swing"] <= trial["target_clear_foot_frames"] <= 2 * min(m["steps"], row["steps"])
            and (trial["swing_height_mae_m"] is None) == (trial["target_clear_foot_frames"] == 0)
            and trial["loaded_in_stance"] <= trial["target_stance_foot_frames"]
            and trial["brake_frames"] <= m["steps"] and (trial["brake_mps"] is None) == (trial["brake_frames"] == 0),
            f"{key} inconsistent foot or braking counts")
    return trial


def read_split(args, pair, split):
    result, old = pair
    label, _, field = SPLITS[split]
    refs = args.refs if split == "dev" else args.blind
    manifest = refs / "manifest.json"
    require(result[field] == old[field] == digest(manifest), f"{split} manifest mismatch")
    rows = read_json(manifest)
    require(set(rows) == set(keys(split)), f"{split} reference IDs")
    clips, start = [], 0
    for key in keys(split):
        row = rows[key]
        require(digest(refs / (key + ".npz")) == row["ref_hash"], f"{key} reference mismatch")
        trial, baseline = (score(data, key, row) for data in pair)
        require(trial["video"] == f"Anon_H1_U42_{split}.mp4" and trial["video_start"] == start,
                f"{key} wrong video or offset")
        start += trial["planned"]
        clips.append(dict(id=key, split=label, name=row["name"], source=row["source"], start=row["start"],
                          group="CMU" if key[0] in "CDE" else "100STYLE", steps=row["steps"], qa=row["qa"],
                          trial=trial, baseline=baseline, change=outcome(trial, baseline),
                          repaired=key in REPAIRED))
    return refs, rows, clips


def foot_trace(path, steps):
    """Store only measured frames. Row zero is the result of control step one."""
    trace = torch.load(path, weights_only=True, map_location="cpu")
    sole, force = trace["sole"], trace["contact"]
    require(sole.shape == (steps, 1, 2, 4, 3) and force.shape == (steps, 1, 4, 2, 3)
            and torch.isfinite(sole).all() and torch.isfinite(force).all(), f"Bad foot trace in {path}")
    height = sole[:, 0, :, :, 2].amin(dim=-1)
    loaded = force[:, 0, :, :, 2].mean(dim=1) > 5
    return dict(height=encode(height.numpy().astype("<f4")), loaded=encode(loaded.numpy().astype("u1")))


def template():
    """Keep the shared skeleton, camera, timeline and MP4 player unchanged."""
    html = (Path(__file__).parent / "src/u4_view.html").read_text(encoding="utf8")
    html = html.replace("U4.0", "U4.2").replace("U3", "U4.2")

    def replace(anchor, value):
        nonlocal html
        require(html.count(anchor) == 1, f"Unexpected player template at {anchor[:50]}")
        html = html.replace(anchor, value)

    replace(">CMU</button>", ">开发集</button>")
    replace(">100STYLE</button>", ">新动作</button>")
    replace("m.group===group", "m.split===group")
    replace('set("subtitle",m.group', 'set("subtitle",m.split+"　·　"+m.group+(m.repaired?"　·　修订参考":"")')
    replace("U4.2 提前终止</option>", '''U4.2 提前终止</option>
    <option value="fixed">仅 U4.2 通过</option><option value="regressed">仅 U4.1 通过</option>
    <option value="retained">均通过</option><option value="unresolved">均未通过</option>
    <option value="repaired">开发集 · 修订参考</option>''')
    replace('(flag==="term"&&m.trial?.terminated)',
            '(flag==="term"&&m.trial?.terminated)||flag===m.change||(flag==="repaired"&&m.repaired)')
    replace(html[html.index("const allTrials="):html.index('let group="全部"')], '''
set("overview",["开发集","新动作"].map(name=>{
 const rows=all.filter(m=>m.split===name)
 const count=field=>rows.filter(m=>m[field].passed).length+" / "+rows.length
 return name+"通过　U4.2 "+count("trial")+"　同参考 U4.1 "+count("baseline")
}).join("　　\\n"))
''')
    replace('<h3>冻结 U4.2</h3>', '<h3>同参考实测</h3>')
    replace('<dl id="metrics"></dl>', '''<table id="scores">
    <thead><tr><th>指标</th><th>U4.2</th><th>U4.1</th></tr></thead><tbody></tbody>
   </table>
   <details class="small" id="definitions"><summary>脚部指标说明</summary>
    每版仅统计实际完成的步数。承重滑速为连续两帧受力超过 5 N、离地低于 1 cm 的鞋底角点平均水平速度。
    摆脚达标按左右脚分别计帧。分母为动作段参考脚底高于 3 cm 的脚帧，分子为其中实测高于 1.5 cm 且受力低于 5 N 的脚帧。
    摆脚高度误差按同一分母计算平均绝对值。支撑承重率指参考脚底低于 5 mm 时，实测竖直力超过 5 N 的比例。
    制动误差为参考水平速度较 6 步前降低至少 20 cm/s 时，实测与参考水平速度向量差的平均模长。无相应样本时显示“—”。
   </details>''')
    replace("在新标签页观看此段 ↗", "观看 U4.2 实测片段 ↗")
    replace('<div id="playbar">', '''<details id="liveFeet" open>
   <summary>足底净空 · cm <span id="footNote"></span></summary>
   <div class="footGrid" title="净空取鞋底四角最低点，负值低于地面。竖直力在本控制步内的均值超过 5 N 计为承重。">
    <div><b style="color:var(--left)">左脚</b>目标 <strong id="target0"></strong>实测 <strong id="measured0"></strong><b id="load0"></b></div>
    <div><b style="color:var(--right)">右脚</b>目标 <strong id="target1"></strong>实测 <strong id="measured1"></strong><b id="load1"></b></div>
   </div>
  </details>
  <div id="playbar">''')
    replace('let group="全部"', 'let soleZ,bearing\nlet group="全部"')
    replace(" touch=decode(m.contact)", ''' touch=decode(m.contact)
 soleZ=new Float32Array(decode(m.feet.height).buffer)
 bearing=decode(m.feet.loaded)''')
    replace(' set("frameLabel",i+" / "+end+" 帧")', ''' set("frameLabel",i+" / "+end+" 帧")
 const measured=i>0&&i<=clip.trial.steps
 $("footNote").className=i&&!measured?"warn":"small"
 set("footNote",!i?"初始姿态 · 暂无实测":measured?"第 "+i+" 帧 · 承重 > 5 N":
  "第 "+clip.trial.steps+" 帧后终止 · 无实测数据")''')
    replace('  set(side?"hr":"hl",fmt(100*z," cm"))', '''  set(side?"hr":"hl",fmt(100*z," cm"))
  const index=(i-1)*2+side
  set("target"+side,fmt(100*z))
  set("measured"+side,measured?fmt(100*soleZ[index]):"—")
  set("load"+side,measured?(bearing[index]?"承重":"未承重"):"—")
  $("load"+side).className=measured&&bearing[index]?"good":"small"''')
    # There is no frame zero in an MP4. Keep manual seeks and loop restarts on step one.
    replace(" i=clamp(Math.round(i),0,end)", " i=clamp(Math.round(i),film?1:0,end)")
    replace(" film=showFilm;loaded=false", " film=showFilm;loaded=false;seek.min=film?1:0")
    # Use the displayed video frame rather than the advancing audio clock when supported.
    replace("function tick(now){", '''const frameEvents=typeof video.requestVideoFrameCallback==="function"
if(frameEvents){
 function presented(now,frame){
  if(film&&loaded&&running&&!video.seeking){
   const n=Math.round(frame.mediaTime*30)-clip.trial.video_start
   if(n>=0&&n<end)update(n+1)
  }
  video.requestVideoFrameCallback(presented)
 }
 video.requestVideoFrameCallback(presented)
}
function tick(now){''')
    replace("    else if(n>=0)update(n+1)", "    else if(!frameEvents&&n>=0)update(n+1)")
    replace("</style>", '''.details .pad{padding-block:10px}
.details dl{gap:4px;margin-top:7px}
#liveFeet{font-size:12px;padding:8px 14px;border-top:1px solid var(--rim)}
#liveFeet summary{cursor:pointer}
#footNote{margin-left:10px}
.footGrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:5px 10px;margin-top:6px}
.footGrid>div{display:flex;align-items:center;justify-content:space-between;gap:3px;color:var(--muted);padding:5px 8px;background:#0e1623;border-radius:6px}
.footGrid strong{font-size:13px;font-weight:600;color:var(--fg);min-width:40px;text-align:right}
.footGrid b:last-child{min-width:38px;text-align:right}
#phase{flex-shrink:0}
@media(min-width:761px){
 section{align-self:start;min-height:clamp(580px,100dvh - 90px,965px);position:sticky;top:8px}
 .stage{min-height:clamp(264px,35vh,480px)}
}
@media(max-height:790px){
 .clip,#playbar{padding-block:8px}
 .controls{margin-top:6px}
}
@media(max-width:760px){
 #overview{white-space:pre-line}
 section:has(#video:not([hidden])) .stage{min-height:0;aspect-ratio:16/9;flex:none}
}
#scores{width:100%;border-collapse:collapse;font-size:12px;margin:6px 0}
#scores th,#scores td{text-align:right;padding:3px 0;white-space:nowrap}
#scores th:first-child{text-align:left;font-weight:400;color:var(--muted)}
#scores th:nth-child(2){color:var(--left)}
#scores tbody tr:nth-child(5){border-top:1px solid var(--rim)}
#definitions summary{cursor:pointer;color:#bfd1ea}
@media(min-width:1111px){main{grid-template-columns:clamp(220px,20vw,315px) minmax(0,1fr) clamp(282px,22vw,333px)}}
</style>''')
    replace(html[html.index(' $("verdict").className='):html.index(" const reasons=")], '''
 const labels={fixed:"仅 U4.2 通过",retained:"均通过",unresolved:"均未通过",regressed:"仅 U4.1 通过"}
 set("verdict",labels[m.change])
 $("verdict").className=t.passed?"good":"bad"
 const speed=v=>v===null?"—":fmt(v*100,"",2)
 const rows=[
  ["结果",v=>v.passed?"通过":v.terminated?"提前终止":"未通过"],
  ["实测 / 计划",v=>v.steps+"/"+v.planned],
  ["关节误差 °",v=>fmt(v.q_deg)],
  ["水平误差 cm",v=>fmt(v.xy_m*100)],
  ["承重滑速 cm/s",v=>speed(v.close_contact_mps)],
  ["摆脚达标",v=>v.target_clear_foot_frames?v.actual_clear_in_swing+"/"+v.target_clear_foot_frames:"—"],
  ["摆脚高度误差 cm",v=>speed(v.swing_height_mae_m)],
  ["支撑承重率",v=>v.target_stance_foot_frames?fmt(100*v.loaded_in_stance/v.target_stance_foot_frames,"%",1):"—"],
  ["制动误差 cm/s",v=>speed(v.brake_mps)],
  ["制动帧数",v=>v.brake_frames]
 ]
 const table=$("scores").tBodies[0]
 table.replaceChildren()
 for(const [label,value] of rows){
  const row=table.insertRow(),h=document.createElement("th")
  h.scope="row";h.textContent=label;row.append(h)
  for(const v of [t,m.baseline]){
   const cell=row.insertCell()
   cell.textContent=value(v)
   if(label==="结果")cell.className=v.passed?"good":"bad"
  }
 }
''')
    replace('set("fail",!t?"":', 'set("fail",!t||t.passed?"":"U4.2 · "+')
    return html


def build(args, clips=None):
    if clips is None:
        pair = evaluations(args.run)
        clips = [clip for s in SPLITS for clip in read_split(args, pair, s)[2]]
    robot = load()
    fk = Kinematics(robot)
    for clip in clips:
        refs = args.refs if clip["split"] == SPLITS["dev"][0] else args.blind
        clip.update(poses(refs / (clip["id"] + ".npz"), clip["steps"], fk, robot))
        clip["feet"] = foot_trace(args.run / (clip["id"] + ".pt"), clip["trial"]["steps"])
    payload = json.dumps(clips, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    html = template().replace("/*CLIPS*/", payload.replace("<", "\\u003c"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf8")
    print("U4.2", len(clips), "same-reference comparisons,", args.out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    build(arguments().parse_args())
