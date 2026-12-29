"""Offline plots of paired, completed R1 probes, using only saved telemetry."""
from pathlib import Path
import json
import sys
import numpy as np


def report(folder):
    colors = ["#536786", "#d36724", "#007d71"]
    runs = []
    for path in sorted(folder.glob("validation_*.json")):
        tag = path.stem.split("_")[-1]
        rows = json.loads(path.read_text(encoding="utf8"))
        if [r["seed"] for r in rows] != [42,43,44] or any(not r["r1_xy"] for r in rows):
            raise ValueError("Requires three completed episodes")
        series = [np.load(folder/f"{key}_{tag}.npy").astype(float)*100
                  for key in ("xy_m","speed_mps")]
        assert all(t.shape==(875,3) and np.isfinite(t).all() for t in series)
        runs.append((int(tag), *series))
    html = """<!doctype html><meta charset=utf-8><title>IRIS OUT · R1</title>
    <style>body{font:16px system-ui;max-width:1060px;margin:4% auto;color:#172942;background:#f6f8fb}
    svg,table{width:100%;background:white;border-radius:12px}text{font:14px system-ui;fill:#43526b}
    td,th{text-align:right;padding:12px;border-bottom:1px solid #e4eaf0}p{line-height:1.7}</style>
    <h1>IRIS OUT ｜ R1 残差试训</h1><p>官方 G1 · PhysX · 种子 42、43、44 · 控制频率 50 Hz</p>"""
    for k, title, start in [(1,"参考与实际根位置的水平距离（cm）",0),(2,"末帧保持期间的根部水平速度（cm/s）",775)]:
        data = [run[k][start:].mean(axis=1) for run in runs]
        cap = max(20, np.ceil(np.max(data)/20)*20)
        html += f'<h2>{title}</h2><svg viewBox="0 0 1040 350">'
        if start==0:
            html += '<rect x="906" y="54" width="104" height="240" fill="#f2f3eb"/><text x="915" y="43">末帧保持</text>'
        for j in range(5):
            y = 294-60*j
            html += f'<path d="M60 {y}H1010" stroke="#dde5ed"/><text x="50" y="{y+5}" text-anchor="end">{cap*j/4:g}</text>'
        for j in range(6):
            html += f'<text x="{60+190*j}" y="325" text-anchor="middle">{start/50+(875-start)/50*j/5:g}s</text>'
        for (it,*_), color, curve in zip(runs,colors,data):
            pts = " ".join(f"{60+950*(i+1)/len(curve):.2f},{294-240*v/cap:.2f}" for i,v in enumerate(curve))
            html += f'<text x="{60+colors.index(color)*155}" y="33" style="fill:{color}">━ 第 {it} 轮</text><polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.3"/>'
        html += '</svg>'
    html += '<p>每个时刻先计算各环境的距离或速率，再对三个种子取平均。保持期间移动距离用速度模长的时间积分估算。</p><table><tr><th>轮次<th>全程均误差 cm<th>舞蹈结束 cm<th>保持均误差 cm<th>保持移动距离 cm<th>最终误差 cm'
    for it,x,v in runs:
        metrics = [x.mean(),x[774].mean(),x[775:].mean(),v[775:].mean()*2,x[-1].mean()]
        html += f'<tr><td>{it}' + ''.join(f'<td>{m:.2f}' for m in metrics)
    (folder/'comparison.html').write_text(html+'</table>',encoding='utf8')


if __name__ == "__main__":
    report(Path(sys.argv[1]))

