"""Generate the post-acceptance view of the U4.6.6 dashboard."""
from defaults466 import U, defaults, read

def main():
    cfg=defaults()
    comparison=read(U/'comparison.json')
    final=read(U/'final_audit.json')
    target=U/'dashboard.html'
    live=target.read_text(encoding='utf8').split('</h1>',1)[1].split('<!--raw-->')[-1].split('</details>')[0]
    best=cfg['measured']
    results=[('冻结 C1',comparison['baseline'])]
    results.extend((k,comparison['trials'][k]) for k in ['natural','replay','teacher'])
    results.extend((v['name'],v) for v in final['results'])
    rows=''
    for key,v in results:
        o,a=v['old'],v['added']
        rows+=f"""<tr><td>{key}</td><td>{o['passed']}</td><td>{o['retained']}</td>
        <td>{o['forgetting_pp']:.3f}</td><td>{a['passed']}</td><td>{a['passed']+o['passed']}</td></tr>"""
    speeds=''.join(f"""<tr><td>{v['n']:,}</td><td>{len(v['ids'])}</td><td>{v['sps']:,}</td>
    <td>{v['margin']:.3f}%</td><td>{'默认' if v==best else '备选' if v['eligible'] else '区间外'}</td></tr>"""
    for v in cfg['full'].values())
    target.write_text(f"""<!doctype html><html lang="zh"><meta charset=utf-8><title>爱音 H1 · U4.6.6 验收</title>
    <style>body{{background:#0e1c2f;color:#ddeaf6;font:16px/1.7 system-ui;margin:4% auto;width:92%;max-width:1140px}}
    table{{width:100%;border-collapse:collapse}}td,th{{text-align:right;padding:6px;border-bottom:1px solid #365068}}
    td:first-child,th:first-child{{text-align:left}}a,h1,strong{{color:#83ebce}}pre,section{{overflow:auto}}
    tbody tr:hover{{background:#1a3551}}</style><h1>爱音 H1 · U4.6.6</h1>
    <strong>验收通过　{best['n']:,} 并行　{best['sps']:,} 步/秒　最低空余 {best['margin']:.2f}%</strong>
    <p>C1 → L 网络 · 30% 旧动作重置 + 冻结教师 · 36 轮短程测试 · 200 条留出未参与</p>
    <a href="defaults.json">默认参数</a>　<a href="comparison.csv">逐动作对照</a>　<a href="final_audit.json">最终复核</a>
    <h2>统一验收 · 每条 16 个位置，至少通过 8 个</h2>
    <p>三组对照均为 25,600 并行。最后一行为默认档独立验收。遗忘按旧动作通过率降幅的正部分取平均。</p>
    <section><table><tr><th>组别</th><th>旧 /327</th><th>保留 /323</th><th>遗忘（百分点）</th><th>新增 /673</th><th>合计 /1000</th></tr>{rows}</table></section>
    <h2>教师方案 · 36 轮吞吐与全程显存</h2>
    <section><table><tr><th>并行</th><th>完整次数</th><th>稳态步/秒</th><th>含短测最低余量</th><th>10%～14%</th></tr>{speeds}</table></section>
    <details><summary>训练日志与短测记录（训练内检查位置数随并行变化）</summary><!--raw-->{live}</details></html>""",encoding='utf8')

if __name__=='__main__':
    main()
