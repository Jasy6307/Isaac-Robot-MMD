"""Atomic, file:// compatible dashboard for the H1 L adaptation runs."""
import os, json, time, html
from bank44 import ROOT
D=ROOT/'U444'
def event(run,step,msg,**facts):
    D.mkdir(exist_ok=True)
    log=D/'events.jsonl'
    row=dict(run=run,step=step,msg=msg,time=time.strftime('%m-%d %H:%M:%S'),**facts)
    with log.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    records=[json.loads(s) for s in log.read_text(encoding='utf8').splitlines()]
    checks=[r for r in records if 'gate' in r]
    history=[r for r in records if 'reward' in r]
    data=history[-1] if history else {}
    cells=[('控制步 / 秒',f"{data.get('sps',0):,}"),('最低剩余显存',str(data.get('free_pct','—'))+'%'),
      ('已采样控制步',f"{data.get('total',0):,}"),('初始配置',f"{data.get('n',22016):,} × 24")]
    page="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <meta http-equiv=refresh content=12><title>爱音 H1 训练 · U4.4.4</title>
    <style>body{margin:4% auto;max-width:1100px;padding:0 4%;font:16px/1.65 system-ui;background:#f4f6fb;color:#192e48}
    h1{font-size:32px;margin:6px 0}h2{font-size:20px;margin:30px 0 8px}small{color:#356498}
    main{display:flex;gap:12px;flex-wrap:wrap}section{padding:16px;border-radius:12px;background:white;flex:auto}
    b{display:block;font-size:22px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}
    th,td{padding:9px;text-align:right;border-bottom:1px solid #e5ebf4}th{background:#213b58;color:white}
    div{overflow:auto}tr.pass{background:#daf6e5}p{margin:8px 0}a{color:#116397}</style>
    <small>ANON　/　MIMICNOW H1　/　U4.4.4a + b　 ·　Isaac Sim 120 / 30 Hz</small>"""
    page+=f'<h1>{html.escape(run)}　·　第 {step} 轮</h1><p>{row["time"]}　{html.escape(msg)}</p>'
    page+='<main>'+''.join(f'<section>{k}<b>{v}</b></section>' for k,v in cells)+'</main>'
    if (D/'index.html').exists():page+='<p><a href="index.html">正式验收逐条报告 →</a></p>'
    def table(title,head,rows):
        return '<h2>'+title+'</h2><div><table><tr>'+''.join('<th>'+c+'</th>' for c in head.split())+'</tr>'+''.join(
            ('<tr class=pass>' if ok else '<tr>')+''.join(f'<td>{c}</td>' for c in line)+'</tr>' for ok,line in rows)+'</table></div>'
    page+=table('训练复测 · 连续两次达标后锁定','运行 轮次 旧版/87 遗忘 新版/87 先导/24 接地/24 骨盆/24 扭转/24 达标',
       [(r['gate'],[r['run'],r['step'],r['old'],f"{r['forgot']:.2%}",r['fix'],r['new'],r['base'],r['tilt'],r['twist'],'✓' if r['gate'] else '—']) for r in checks[::-1]])
    page+='<small>门槛为旧版 ≥86、正向遗忘 ≤1%、新版 ≥80、完整先导 ≥16。训练复测不替代锁定后的 16 位置验收。</small>'
    page+=table('实际采样与更新 · 每轮','运行 轮次 原生 续步 保持 扭转增益 回报 KL 学习率 秒/轮',
       [(False,[r['run'],r['step'],*r['samples'],f"{r['gain']:.2f}",f"{r['reward']:.3f}",f"{r['kl']:.4f}",f"{r['lr']:.7f}",f"{r['sec']:.2f}"]) for r in history[::-1]])
    tmp=D/'dashboard.tmp'
    tmp.write_text(page+'</html>',encoding='utf8')
    os.replace(tmp,D/'dashboard.html')
    print(row['time'],run,step,msg,flush=True)
if __name__=='__main__':event('U444',0,'输入校验与采样准备')
