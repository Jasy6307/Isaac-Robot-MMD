"""Offline C1 acceptance dashboard; no history, network or third-party JS."""
import json
from c1 import read,digest,protocol

def publish(folder):
    result=read(folder/'acceptance.json')
    assert result['verified'] and result['model']==protocol()['model']
    names=dict(retained='保留',train='新增训练',validation='验证',blind='盲测',historical='历史',fresh='Z 批',novel='Y 批')
    rows=[]
    for split in ['prior','novel']:
        src=folder/split
        assert result['hashes'][split]==digest(src/'audit.json')
        assert read(src/'audit.json')['summary']==digest(src/'summary.json')
        for k,v in read(src/'summary.json')['items'].items():
            rows.append([names[v['group']],k,v['name'],sum(v['outcomes']),'/'.join(v['movie']['fail']) or '通过'])
    assert len(rows)==456
    page="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>爱音 H1 · C1</title><style>
body{max-width:1050px;margin:4% auto;padding:0 18px;background:#101d2e;color:#dce7f4;font:16px/1.65 system-ui}
strong{color:#73efd2}small{color:#b0c7d9}table{width:100%;text-align:left;border-collapse:collapse}
th,td{padding:7px;border-bottom:1px solid #304862}th{position:sticky;top:0;background:#1b3450}
input,select{background:#203751;color:white;padding:9px;border:1px solid #446287;border-radius:5px}
.bad{color:#ffb88b}a{color:#87d2ff}</style>
<h1>爱音 H1 · C1 冻结验收</h1>
<strong>423 / 456</strong>　训练 323 / 327　留出 59 / 81　Z 批 21 / 24　Y 批 20 / 24
<p>种子 450 · 第 1,920 轮 · 120 / 30 Hz · 7,296 条轨迹 · 逐位置通过状态及步数全部一致</p>
<p><a href="acceptance.json">验收记录</a>　<small>每条至少 8 个位置通过。最右列仅显示第一个位置。</small></p>
<input id="q" placeholder="搜索分组、编号、名称"> <select id="mode"><option>全部</option><option>仅未通过</option><option>仅部分位置通过</option></select>　<span id="cnt"></span>
<table><thead><tr><th>分组<th>编号<th>动作<th>位置通过<th>首位置结果</tr></thead><tbody id="list"></tbody></table>
<script>
const rows=DATA,el=id=>document.getElementById(id);
function show(){
const f=el('mode').selectedIndex,q=el('q').value.toLowerCase();
let a=rows.filter(r=>r.slice(0,3).join(' ').toLowerCase().includes(q)&&[true,r[3]<8,r[3]>0&&r[3]<16][f]);
el('cnt').textContent=a.length+' 条';el('list').replaceChildren();
for(let r of a){let tr=el('list').insertRow();if(r[3]<8)tr.className='bad';
r.forEach((v,i)=>tr.insertCell().textContent=i===3?v+'/16':v)}}
el('mode').onchange=el('q').oninput=show;show()</script></html>"""
    (folder/'dashboard.html').write_text(page.replace('DATA',json.dumps(rows,ensure_ascii=False).replace('<',r'\u003c')),encoding='utf8')
