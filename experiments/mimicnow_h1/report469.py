"""Render a standalone diagnostic index from the archived metrics."""
from probe469 import U,read
from html import escape
def main():
    s=read(U/'summary.json')
    d=read(U/'diagnosis.json')
    p=read(U/'physics.json')
    b=read(U/'balance.json')['summary']
    page=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>爱音 H1 · U4.6.9</title>
<style>body{background:#111d2d;color:#deeafb;font:16px/1.7 system-ui;margin:4% auto;width:94%;max-width:1100px}h1,a,strong{color:#91edcf}section{overflow:auto}th,td{padding:6px 10px;border-bottom:1px solid #304766;text-align:right}th:first-child,td:first-child{text-align:left}table{width:100%;border-collapse:collapse}tr:hover{background:#1b3850}small{color:#adbfda}svg{width:100%;min-width:580px}button{background:#1a3a54;color:white;padding:6px 10px;border:0}p{max-width:920px}</style>
<h1>爱音 H1 · 起跳与动态平衡</h1><strong>U4.6.9　/　冻结 U4.6.8　/　仅诊断</strong>
<p>10 条高跳的 160 个位置全部提前终止。其中 88 个在参考落地后的前 12 帧内终止。起跳速度不足、空中姿态和落地状态需要一起检查。</p>
<a href="motion.csv">1,200 条参考与执行明细</a>　<a href="drive.csv">驱动诊断</a>　<a href="../../../media/recordings/Anon_H1_U468/index.html">上轮对比录像</a>
<h2>质心竖直速度 · m/s</h2><p>参考双脚连续离地超过 3 厘米的首帧。绿色为参考，橙色为 U4.6.8 首位置。仅列出参考峰值超过 10 厘米的动作。</p>
<section><svg viewBox="0 0 860 420" fill="#e7effa">''']
    for i,(k,v) in enumerate(s['high'].items()):
        y=i*41+14
        page.append(f'<text x="4" y="{y+9}">{k}</text>')
        for j,(field,color) in enumerate([('ref_speed','#88e5c4'),('actual_speed','#f8b773')]):
            a=v[field];w=abs(a)*190
            page.append(f'<rect x="{195+min(0,a)*190}" y="{y+j*15-8}" height="10" width="{w}" fill="{color}"/><text x="{201+max(0,a)*190}" y="{y+j*15+2}" font-size="13">{a:.2f}</text>')
    page.append('</svg></section>')
    def table(title,cols,rows):
        page.append('<h2>'+title+'</h2><section><table><tr>'+''.join('<th>'+c+'</th>' for c in cols)+'</tr>')
        for row in rows:page.append('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>')
        page.append('</table></section>')
    table('高跳参考与执行',['动作','峰值 cm','质心竖向拟合偏差 mm','支撑失败帧','加倍力矩补回帧','峰值时质心高度差 cm'],
        [[k,round(v['ref_peak_cm'],1),round(v['z_error_mm'],1),len(p[k]['failed']),p[k]['rescue'],round(v['peak_error_cm'],1)] for k,v in s['high'].items()])
    page.append('<small>支撑失败指参考逆动力学筛查未通过。峰值时高度差为实测减参考。重力拟合偏差取腾空段绝对最大值。</small>')
    keys=['train跳跃与落地','held跳跃与落地','train单脚支撑','held单脚支撑','train落脚制动','held落脚制动']
    labels=['原设定','力矩 ×2','速度 ×2','两者 ×2','提高刚度和阻尼','残差 ×1.25','残差 ×0.75','恢复原设定']
    table('同位置对照 · 通过条数',['参数','训练跳跃 /12','留出跳跃 /10','训练单脚 /113','留出单脚 /36','训练制动 /69','留出制动 /16'],
        [[label]+[r[k]['passed'] for k in keys] for label,r in zip(labels,s['probes'].values(),strict=True)])
    page.append('<small>专项场景重新分配位置，主要比较表内变化。正式评测单脚留出为 15/36，本场景为 16/36。</small>')
    table('高跳隔离测试',['介入','未提前终止 /160','通过位置 /160','通过动作 /10'],
        [[label,r['completed'],r['pass_count'],len(r['passed'])] for label,r in zip(['原设定','写回零增量','补半量速度','补全量速度','参考腾空首帧起算','参考落地首帧起算','重复原设定'],s['launch'].values(),strict=True)])
    page.append('<small>参考状态起算会缩短任务，不能与整段通过率等同。</small>')
    table('单脚失稳前的水平外推质心误差',['距终止帧','提前终止组中位数 cm','通过组同帧对照 cm'],[[f'{k} 帧',*[round(100*t,1) for t in v['medians'][:2]]] for k,v in b.items()])
    page.append('<p>完整说明见项目文档 40-u469.md。未修改权重、USD 或执行器默认参数。</p></html>')
    (U/'dashboard.html').write_text(''.join(page),encoding='utf8')
if __name__=='__main__':main()
