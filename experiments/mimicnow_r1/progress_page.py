"""Self-refreshing local dashboard, dedicated to one R1 run."""
from datetime import datetime
import json


def render(folder, args, phase):
    metrics = folder / "metrics.jsonl"
    rows = [json.loads(line) for line in metrics.read_text().splitlines()] if metrics.exists() else []
    step = rows[-1]["iteration"] if rows else 0
    total = args.iterations or 0
    html = f"""<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="10">
    <title>IRIS OUT · MimicNow R1</title><style>
    body{{background:#101926;color:#eef4ff;font:16px system-ui;margin:5% auto;width:90%;max-width:1040px}}
    h2,small{{color:#6de3ca}}td,th{{padding:8px 14px;text-align:right;border-bottom:1px solid #354258}}
    progress,table{{width:100%}}progress{{accent-color:#6de3ca}}</style>
    <small>{folder.name} · {datetime.now():%Y-%m-%d %H:%M:%S} · {args.envs} 环境 · {args.dynamics}</small>
    <h1>IRIS OUT · MimicNow R1</h1><h2>{phase}　{step} / {total}</h2>
    <progress value="{step}" max="{total or 1}"></progress>
    <h2>三种子整段验收</h2><table><tr><th>轮次<th>完成<th>严格通过<th>平均 cm<th>保持均速 cm/s<th>末帧 cm"""
    for path in sorted(folder.glob("validation_*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        good = [r["r1_xy"] for r in records if r["r1_xy"]]
        html += f'<tr><td>{int(path.stem.split("_")[-1])}<td>{len(good)}/3<td>{sum(r["acceptance_passed"] for r in records)}/3'
        for key in ("mean_m","hold_speed_mps","final_m"):
            html += f"<td>{sum(r[key] for r in good)*100/3:.2f}" if len(good)==3 else "<td>—"
    html += "</table><h2>最近采样窗口</h2><table><tr><th>轮次<th>平均奖励<th>水平误差 cm<th>失败<th>完成"
    for r in rows[-15:][::-1]:
        html += f'<tr><td>{r["iteration"]}<td>{r["reward"]:.3f}<td>{r["xy_m"]*100:.2f}<td>{r["failures"]}<td>{r["completed"]}'
    tmp = folder / "dashboard.tmp"
    tmp.write_text(html + "</table>", encoding="utf-8")
    tmp.replace(folder / "dashboard.html")

