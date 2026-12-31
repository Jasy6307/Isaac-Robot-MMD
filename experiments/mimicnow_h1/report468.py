"""Static performance and per-clip comparison with a linked 720p player."""
from eval468 import U,digest,read
from movie443 import MEDIA
import csv,html,json
media=MEDIA/'Anon_H1_U468'
style="""<meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>爱音 · U4.6.8</title>
<style>body{font:16px/1.65 system-ui;color:#dae7f7;background:#101b2b;max-width:1100px;margin:3% auto;padding:0 2%}
a,strong,h1{color:#85efcc}table{border-collapse:collapse;width:100%}td,th{padding:6px;border-bottom:1px solid #344962;text-align:right}td:first-child,th:first-child{text-align:left}
button,input,select{color:inherit;background:#223754;border:1px solid #456180;border-radius:6px;margin:4px;padding:8px;cursor:pointer}
button:hover,button.active{background:#185452}section{overflow:auto}video{width:100%;max-height:66vh}tr:hover{background:#1c3549}</style>"""
names=dict(old='旧动作',added='新增训练',train='训练合计',validation='验证',blind='盲测',held='留出合计',all='全部')
def report():
    cmp=read(U/'comparison.json')
    choice=read(U/'choice.json')
    train=read(U/'training_audit.json')
    assert train['choice']==digest(U/'choice.json') and cmp['selected']==choice['selected']
    rows=''
    for group,label in list(names.items())+[(g+c,names[g]+c) for g in ('train','held') for c in ('单脚支撑','跳跃与落地','落脚制动')]:
        v=cmp['groups'][group];a,b=v['baseline'],v['selected']
        rows+=f"<tr><td>{label}</td><td>{b['n']}</td><td>{a['passed']}</td><td>{b['passed']}</td><td>{b['passed']-a['passed']:+d}</td><td>{len(b['gained'])}</td><td>{len(b['lost'])}</td><td>{b['replica']:.2%}</td></tr>"
    header=f"""<h1>爱音 H1 · U4.6.8</h1><p>第 {choice['selected']['step']} 轮　/　24,064 并行　/　冻结 U4.6.7 教师　/　120 · 30 Hz</p>
    <h2>正式对比 · 每条至少 8/16 个位置通过</h2><section><table><tr><th>分组<th>条数<th>U4.6.7<th>U4.6.8<th>净增<th>转好<th>退步<th>新策略位置通过率</tr>{rows}</table></section>"""
    data=list(csv.DictReader((U/'comparison.csv').open(encoding='utf-8-sig')))
    assert len(data)==1200
    curve=''.join(f"<tr><td>{v['step']}<td>{v['jumps']}<td>{v['kept']}<td>{v['single']}<td>{v['total']}<td>{v['forget']:.3f}<td>{'合格' if v['eligible'] else '未达标'}</tr>" for v in choice['history'])
    dash=style+header+f"""<p><a href="../../../media/recordings/Anon_H1_U468/index.html">720P 三列对比回放</a>　<a href="comparison.csv">下载明细</a>　<a href="choice.json">选权记录</a>　<a href="training_audit.json">采样复核</a></p>
    <h2>训练内检查 · 每条 24 个位置</h2><p>正式采样 {train['samples']:,} 步，平均 {train['sps']:,} 步/秒，最低空余 2,863 MiB。训练内检查与最终验收使用的位置数不同。</p>
    <section><table><tr><th>轮次<th>跳跃 /12<th>保留 /969<th>单脚 /113<th>总计<th>遗忘百分点<th>门槛</tr>{curve}</table></section>
    <h2>逐条查看 · 通过位置数 /16</h2><input id=q placeholder="动作编号或名称"><select id=g><option value="">全部分组</option>"""+''.join(f'<option value="{k}">{names[k]}</option>' for k in ['old','added','validation','blind'])+"""</select>
    <select id=t><option value="">全部结果</option><option>转好</option><option>退步</option><option>均通过</option><option>均未过</option></select><span id=num></span>
    <section><table><thead><tr><th>编号<th>动作<th>U4.6.7<th>U4.6.8<th>结果</tr></thead><tbody id=body></tbody></table></section>
    <script>const data="""+json.dumps([[r['id'],r['name'],int(r['U467']),int(r['U468']),r['group']] for r in data],ensure_ascii=False).replace('<','\\u003c')+""";
    function draw(){let b=document.querySelector('#body');b.replaceChildren();for(let [id,n,a,c,h] of data){
    let s=a>=8?(c>=8?'均通过':'退步'):(c>=8?'转好':'均未过');
    if(g.value&&g.value!=h||t.value&&t.value!=s||!(id+n).toLowerCase().includes(q.value.toLowerCase()))continue;
    let r=b.insertRow();for(let v of [id,n,a,c,s])r.insertCell().textContent=v}num.textContent=b.rows.length+' 条'}
    q.oninput=g.onchange=t.onchange=draw;draw()</script>"""
    (U/'dashboard.html').write_text(dash,encoding='utf8')
    if not all((U/f'render_{k}/audit.json').is_file() for k in ['train','validation','blind']):return
    page=style+'<h1>爱音 · 真人动作对比</h1><p>左为重定向参考，中为 U4.6.7，右为 U4.6.8。画面回放第 1 个位置，分数显示全部 16 个位置。终止后该列定格。选例包含改善、失败和稳定动作。</p>'
    page+='<video controls id="v" src="blind.mp4" preload="metadata"></video>'
    for k in ('blind','validation','train'):
        audit=read(U/f'render_{k}/audit.json')
        assert audit['models']==cmp['models'] and audit['sha256']==digest(media/(k+'.mp4'))
        print(k,audit['frames'],audit['frames']/30)
        page+=f'<h3><a href="{k}.mp4">{names[k]} · {audit["frames"]/30:.1f} 秒</a></h3>'
        for r in audit['timeline']:
            page+=f"""<button onclick="playclip(this,'{k}.mp4',{r['start']/30})" title="{html.escape(r['title'])}">{r['key'].split('_')[-1]}</button>"""
    page+='''<script>function playclip(btn,url,s){let v=document.querySelector('video');if(v.getAttribute('src')!=url)v.src=url;v.currentTime=s;v.play();document.querySelectorAll('button').forEach(b=>b.classList.toggle('active',b==btn));v.scrollIntoView({block:'nearest'})}</script>'''
    (media/'index.html').write_text(page+header+'<p><a href="../../../output/mimicnow_h1/U468/dashboard.html">查看全部 1,200 条结果</a></p>',encoding='utf8')
if __name__=='__main__':report()
