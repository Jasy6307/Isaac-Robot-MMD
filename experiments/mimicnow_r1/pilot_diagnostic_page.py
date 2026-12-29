"""Local comparison charts from already collected diagnostic traces."""
import json
import sys
from pathlib import Path
import numpy as np
from diagnose_pilot import PILOT

folder = Path(sys.argv[1])
stats = json.loads((folder/"analysis.json").read_text())
page = """<!doctype html><meta charset="utf-8"><title>IRIS OUT · 残差诊断</title>
<style>body{font:16px system-ui;max-width:1000px;margin:4% auto;color:#102842;background:#f7f9fc}
table,svg{background:white;width:100%;border-radius:12px}td,th{text-align:right;padding:8px;border-bottom:1px solid #eee}
p{line-height:1.7}text{font:14px system-ui;fill:#425572}h2{margin-top:36px}
b{color:#00756e}i{font-style:normal;color:#ae511b}</style>
<h1>IRIS OUT · R1 残差诊断</h1>
<p>同一官方动力学配置，12,288 个环境，使用种子 42、43、44。曲线为每一控制步三个种子的均值，灰底为末帧保持的两秒。</p>"""
colors = ["#00756e","#c56528"]


def plot(lines, cap):
    s = '<svg viewBox="0 0 1000 254"><rect x="862" y="20" width="106" height="195" fill="#f0f1ee"/>'
    for j in range(6):
        y = 215-39*j
        s += f'<path d="M56 {y}H968" stroke="#dde5ed"/><text x="48" y="{y+4}" text-anchor="end">{cap*j/5:g}</text>'
        s += f'<text x="{56+j*182.4}" y="241" text-anchor="middle">{j*3.5:g}s</text>'
    for a,c in zip(lines,colors):
        pts=" ".join(f"{56+912*(j+1)/875:.1f},{215-195*y/cap:.2f}" for j,y in enumerate(a))
        s+=f'<polyline points="{pts}" stroke="{c}" fill="none" stroke-width="1.8"/>'
    return s+"</svg>"


data=[np.load(folder/f"replay{i}.npz") for i in (50,100)]
res=[np.rad2deg(.08*np.tanh(t["trace"][:,:,167:196])) for t in data]
page += "<h2>关节目标修正幅度（°）</h2><p><b>第 50 轮</b>　<i>第 100 轮</i>　各时刻对 29 个关节、3 个种子取均方根。允许上限为 ±4.58°。</p>"
curves=[np.sqrt((v*v).mean((1,2))) for v in res]
page+=plot(curves,np.ceil(np.max(curves)*20)/20)
page+="<h2>输入敏感性（°）</h2><p>保持其他输入不变，仅对当前帧指定通道做修改。数值是修改前后关节目标差的均方根，不代表闭环重新执行的效果。通道数量和量纲不同。</p><table><tr><th>输入处理<th>第 50 轮<th>第 100 轮"
for k,l in [("xy_removed_deg","水平误差清零"),("xy_reversed_deg","水平误差反向"),("velocity_removed_deg","水平速度误差清零"),("base_removed_deg","基础动作清零"),("normalized_obs_removed_deg","官方标准化观测清零")]:
    page+=f"<tr><td>{l}"+''.join(f'<td>{stats[i][k]["rms"]:.5f}' for i in ("50","100"))
page+="</table><h2>原验收与复测的水平位置误差（cm）</h2><p><b>原验收</b>　<i>本次冻结复测</i>　初始位置误差相同，随后轨迹出现分歧。单次末帧误差不能代表稳定改善。</p>"
for i,t in zip((50,100),data):
    lines=[np.load(PILOT/f"xy_m_{i:06d}.npy").mean(1)*100,t["xy"].mean(1)*100]
    page+=f"<h3>第 {i} 轮</h3>"+plot(lines,max(200, np.ceil(np.max(lines)/50)*50))
page+="<h2>各关节修正均方根（°）</h2><table><tr><th>关节<th>第 50 轮<th>第 100 轮"
for k in sorted(stats["100"]["joint_rms_deg"],key=stats["100"]["joint_rms_deg"].get,reverse=True):
    page+=f"<tr><td>{k}"+''.join(f'<td>{stats[i]["joint_rms_deg"][k]:.4f}' for i in ("50","100"))
(folder/"diagnosis.html").write_text(page+"</table>",encoding="utf8")

