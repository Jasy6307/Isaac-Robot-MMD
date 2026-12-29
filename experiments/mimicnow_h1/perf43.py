"""Compare real transitions, repeated evaluation and GPU reserve for matched PPO runs."""
from pathlib import Path
import json,sys,time,statistics,html
from hashlib import sha256
from src.d20_monitor import write
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
out=root/'U43perf'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return sha256(p.read_bytes()).hexdigest()

def results(folder):
    p=read(folder/'throughput.json')
    duration=p['seconds']
    it=p['rounds']
    info=read(folder/'training.json')
    args=info['args']
    assert duration>=args['budget']>0 and it<=args['rounds']
    assert len(p['timings'])==it and len(p['validation_seconds'])==2
    assert args['sd']==args['end'] and p['n']==args['n'] and p['step_samples']==args['n']*24
    assert (folder/'gpu.json').exists() and '训练完成' in (folder/'dashboard.html').read_text(encoding='utf8')
    samples=read(folder/'gpu.json')
    minimum=min(v[1] for v in samples)
    total=p['gpu']['total_mib']
    reserve=minimum*100/total
    valid=reserve>=10.
    old=read(folder/'check0000.json')
    new=read(folder/f'check{it:04}.json')
    assert old.keys()==new.keys() and len(old)==75
    def roll(d):
        y=list(d.values())
        return dict(dev=sum(v['pass_rate'] for v in y[:54]),extra=sum(v['pass_rate'] for v in y[54:]),
                    passed=sum(v['pass_rate'] for v in y),survive=sum(v['full'] for v in y),
                    steps=sum(v['steps'] for v in y),slip=statistics.mean(v['slip'] for v in y),
                    E05=d['E05']['steps'],brake=statistics.mean(v['brake'] for v in y))
    a,b=roll(old),roll(new)
    common=dict(args={k:v for k,v in args.items() if k not in ('n','run')},parent=info['parent_sha256'],
                seals=info['seals'],code=digest(folder/'entry.py'))
    return dict(name=folder.name,common=common,n=p['n'],rounds=it,transitions=p['step_samples']*it,
        total_mib=total,free_mib=minimum,reserve=reserve,eligible=valid,time=duration,wall=p['wall_seconds'],
        check=sum(p['validation_seconds']),train_per_s=p['real_per_s'],median_per_s=p['median_per_s'],
        wall_per_s=p['step_samples']*it/p['wall_seconds'],gpu_pct=p['gpu']['gpu_pct'],seconds_iter=duration/it,
        before=a,after=b,net_per_min=(b['passed']-a['passed'])*60/duration,
        steps_per_min=(b['steps']-a['steps'])*60/duration)

def main():
    out.mkdir(exist_ok=True)
    rows=sorted([results(p) for p in root.glob('U43n[0-9]*') if (p/'gpu.json').exists() and
                    '训练完成' in (p/'dashboard.html').read_text(encoding='utf8')],key=lambda r:r['n'])
    assert rows and all(x['common']==rows[0]['common'] for x in rows)
    ok=[x for x in rows if x['eligible']]
    pick=max(ok,key=lambda x:x['train_per_s'])
    data=dict(asof=time.strftime('%Y-%m-%d %H:%M:%S'),fastest_eligible=pick['n'],runs=rows)
    write(out/'perf.json',json.dumps(data,indent=2))
    s="""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>U4.3 · 并行实测</title>
    <style>body{max-width:1320px;background:#101b29;color:#edf5f8;margin:5% auto;padding:0 24px;
    font:15px/1.65 "Microsoft YaHei",sans-serif}h1{font-size:28px}h2{font-size:20px;color:#71dcc8}
    a{color:#9ddaff}th,td{padding:10px;text-align:right;border-bottom:1px solid #355166;white-space:nowrap}
    table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}section{overflow:auto}
    .best{background:#184544}.low{color:#fcb39c}p{color:#c4d4db}</style>
    <h1>爱音 U4.3 · PPO 并行测试</h1>"""
    s+=f"<p>{data['asof']}　·　RTX 5090 D v2　·　Isaac Sim 120 / 30 Hz　·　{len(rows)} 个已完成档位</p>"
    s+=f"<h2>显存至少留 10% 时，当前吞吐最高为 {pick['n']:,} 并行，每秒 {pick['train_per_s']:,.0f} 条转移</h2>"
    s+="<p>同一初始权重、参考库、随机种子、时长和训练参数。每轮每环境 24 步，PPO 更新 4 遍，每遍 6 个小批量。每条真实控制转移只计一次。点击并行数可查看该次看板。</p>"
    s+="<section><table><thead><tr>"+"".join(f"<th>{t}</th>" for t in ["并行","轮数","训练秒","秒/轮","训练步/秒","相对 4096","连启动与验收<br>步/秒","最低显存余量","开发 /54","扩充 /21","E05 步数","通过数变化/分"])+"</tr></thead><tbody>"
    for row in rows:
        c='best' if row is pick else 'low' if not row['eligible'] else ''
        s+=f'<tr class="{c}"><td><a href="../{row["name"]}/dashboard.html">{row["n"]:,}</a></td>'
        for k,fmt in [('rounds','d'),('time','.1f'),('seconds_iter','.2f'),('train_per_s',',.0f')]:
            s+='<td>'+format(row[k],fmt)+'</td>'
        s+=f"<td>{row['train_per_s']/rows[0]['train_per_s']:.2f}×</td><td>{row['wall_per_s']:,.0f}</td><td>{row['reserve']:.2f}%</td>"
        for k in ('dev','extra','E05'):
            s+=f"<td>{row['before'][k]:.2f} → {row['after'][k]:.2f}</td>"
        s+=f"<td>{row['net_per_min']:+.2f}</td></tr>"
        print(row['n'],round(row['train_per_s']),round(row['reserve'],2),*[round(row[k],2) for k in ['net_per_min','steps_per_min']])
    s+="</tbody></table></section><p>计时含仿真、奖励、采样、重置和 PPO 更新，其他阶段单列。显存取 NVML 整卡 0.1 秒采样的最低余量。每档用当前环境按场景原点重复检查，表中为每条通过率之和。短时间单次测量会有波动，尤其是初始策略已通过大多数动作时。最终结论看单环境验收。</p>"
    s+='<p><a href="perf.json">完整记录</a></p></html>'
    write(out/'dashboard.html',s)
if __name__=='__main__':main()
