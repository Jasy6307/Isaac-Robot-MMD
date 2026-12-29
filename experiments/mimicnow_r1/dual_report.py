"""Compare full-sequence probes, never compare training windows as full episodes."""
from pathlib import Path
import sys
import json
import numpy as np


def compare(new):
    old = new.parent/"20261228_183012_148116"
    configs = [json.loads((p/"config.json").read_text()) for p in (old,new)]
    for key in ("backend","base_sha256","h5_sha256","envs","seed","physics_hz","control_hz","limit_rad"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(key)
    page = """<!doctype html><meta charset=utf-8><title>IRIS OUT · R1 双分支对照</title>
    <style>body{max-width:1100px;margin:4% auto;color:#142f45;background:#f4f7fb;font:16px system-ui}
    p{line-height:1.7}table,svg{background:white;width:100%;border-radius:10px}
    td,th{padding:10px 8px;border-bottom:1px solid #e4ebf2;text-align:right}text{font:14px system-ui;fill:#364b62}
    h2{margin-top:35px}b{color:#006c64}</style>
    <h1>IRIS OUT · R1 双分支试训</h1><p>官方 G1 动力学 · 12,288 环境 · 验收种子 42、43、44 · 50 Hz · 15.5 秒动作 + 2 秒保持</p>
    <h2>整段验收</h2><p>位置误差为水平距离，单位 cm。保持均速为最后两秒根部水平速度模长的均值，单位 cm/s。各指标先逐种子计算再平均。</p>
    <table><tr><th>版本<th>轮次<th>完成<th>严格通过<th>全程均值<th>P95<th>舞蹈结束<th>保持均值<th>保持均速<th>最终"""
    rows = []
    plots = []
    keys = ["mean_m","p95_m","dance_end_m","hold_mean_m","hold_speed_mps","final_m"]
    for p,label in [(old,"单分支"),(new,"双分支")]:
        for f in sorted(p.glob("validation_*.json")):
            ix = f.stem.split("_")[-1]
            records = json.loads(f.read_text(encoding="utf8"))
            assert [r["seed"] for r in records]==[42,43,44]
            n = sum(bool(r["r1_xy"]) for r in records)
            passed = sum(r["acceptance_passed"] for r in records)
            page+=f"<tr><td>{label}<td>{int(ix)}<td>{n}/3<td>{passed}/3"
            row = dict(version=label,iteration=int(ix),completed=n,strict=passed)
            if n==3:
                for k in keys:
                    y = np.mean([r["r1_xy"][k] for r in records])*100
                    row[k.rsplit("_",1)[0]+("_cmps" if k.endswith("mps") else "_cm")] = round(float(y),3)
                    page+=f"<td>{y:.2f}"
                if p==new or int(ix)==100:
                    plots.append((label+str(int(ix)),*[np.load(p/f"{name}_{ix}.npy").mean(1)*100
                                                     for name in ("xy_m","speed_mps")]))
            else:
                page+="<td colspan=6>未全部完成"
            rows.append(row)
    page+="</table><p>训练起点分布不同。仅比较从同一首帧开始的验收。相同种子的物理轨迹也可能分歧，注意结合三个种子的分布判断。</p>"
    for idx,title,start in [(1,"水平位置误差（cm）",0),(2,"保持期水平速度（cm/s）",775)]:
        page+=f'<h2>{title}</h2><svg viewBox="0 0 1040 350">'
        cap=max(10,np.ceil(max(max(v[idx][start:]) for v in plots)/20)*20)
        for j in range(6):
            y=294-j*48
            page+=f'<path d="M60 {y}H1010" stroke="#dbe4ed"/><text x="50" y="{y+5}" text-anchor="end">{cap*j/5:g}</text>'
            page+=f'<text x="{60+j*190}" y="325" text-anchor="middle">{start/50+(875-start)*j/250:g}s</text>'
        for j,(v,col) in enumerate(zip(plots,["#8746b2","#64788a","#ca7322","#007569"])):
            data=v[idx][start:]
            pts=" ".join(f"{60+950*(i+1)/len(data):.1f},{294-240*x/cap:.1f}" for i,x in enumerate(data))
            page+=f'<text x="{60+j*197}" y="33" style="fill:{col}">━ {v[0]} 轮</text><polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.9"/>'
        page+="</svg>"
    metrics=[json.loads(l) for l in (new/"metrics.jsonl").read_text().splitlines()]
    page+="<h2>PPO 诊断</h2><p>每十轮取均值。XY 响应为仅将当前水平误差输入清零时，确定性关节修正变化的均方根。KL 为小批量更新前相对采样策略的解析 KL。</p><table><tr><th>轮次<th>KL<th>裁剪率<th>价值解释方差<th>修正 RMS °<th>XY 响应 °<th>采样 RMS °<th>保持占比"
    for i in range(0,len(metrics),10):
        block=metrics[i:i+10]
        page+=f"<tr><td>{i+1}–{i+len(block)}"
        for k in ("kl","clip_fraction","explained_variance","actor_rms_deg","xy_response_deg","sampled_rms_deg","hold_fraction"):
            page+=f"<td>{np.mean([r[k] for r in block]):.4f}"
    (new/"comparison.html").write_text(page+"</table>",encoding="utf8")
    (new/"comparison.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
    print(rows[-1])


if __name__=="__main__":
    compare(Path(sys.argv[1]))

