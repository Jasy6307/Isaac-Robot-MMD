"""Offline training curve, timing and filterable matched-motion results."""
from bank44 import ROOT,read
import csv,json
D=ROOT/'U451'
def main():
    time=read(D/'time.json')
    points=[dict(step=480,total=time['initial']['total'],cumulative=time['historical']['C']['seconds']),*time['rows']]
    items=[]
    for key,label in [('train','训练'),('held','既有留出'),('fresh','新动作')]:
        with (D/(key+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                items.append([label,r['id'].split('_')[1],r['name']]+[int(r[t]) for t in ['A','B','C480','C1080','matchB','C','last']])
    assert len(items)==432
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>爱音 H1 · U4.5.1</title>
<style>
body{background:#0d1729;color:#e6edf8;font:16px/1.55 system-ui;margin:3% auto;width:min(1120px,94%)}h1{font-size:28px}h2{font-size:20px;margin-top:26px}
a{color:#8bdbff;margin-right:16px}p{color:#b5c9e2}section{background:#17253b;border:1px solid #31435b;padding:1em;border-radius:14px}
svg{display:block;width:100%}svg text{font:14px system-ui;fill:#cfe4ed}circle{cursor:pointer}circle:hover{r:7;fill:white}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right}th,td{border-bottom:1px solid #354358;padding:7px}
td:nth-child(-n+3),th:nth-child(-n+3){text-align:left}th{background:#26364e;position:sticky;top:0}
select,input{background:#26364e;color:white;padding:8px;border:1px solid #556980;margin:4px;border-radius:4px}
.ok{color:#84e8ce}.no{color:#ffad8f}.scroll{max-height:600px;overflow:auto}#detail{color:#9ce9db}
</style>
<h1>爱音 H1 · U4.5.1 独立基座训练</h1>
<p>A 为冻结 U4.4.5，B 为继承后续训 240 轮，C 从随机参数开始。C1800 按训练集选出，C1920 为计划末轮。</p>
<section><b>训练内通过数 / 327</b><svg viewBox="0 0 1060 302" id="chart"></svg>
<div id="detail"></div><p>点击检查点查看累计用时。虚线为 A、B 训练内成绩，纵轴起点为 80。累计时间包含启动及段内检查，不含独立复测、正式验收和录像。</p></section>
<h2>720P · 30 fps</h2>
<nav>VIDEO_LINKS</nav>
<h2>统一验收 · 每条至少 8/16 个位置通过</h2>
<div><select id="group"><option>全部</option><option>训练</option><option>既有留出</option><option>新动作</option></select>
<select id="compare"><option>全部结果</option><option>C1920 比 B 新增</option><option>C1920 比 B 退步</option><option>C1800 与 C1920 不同</option><option>C1920 未通过</option></select>
<input id="search" placeholder="查编号、动作名称"></div><p id="stats"></p>
<div class="scroll"><table><thead><tr><th>分组</th><th>编号</th><th>动作</th><th>A</th><th>B</th><th>C480</th><th>C1080</th><th>C1680</th><th>C1800</th><th>C1920</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>24 条新动作沿用 U4.5.0 已封存并测过的参考。位置重复用于检查场景敏感性。</p>
<script>
const pts=POINTS,items=ITEMS,el=id=>document.getElementById(id);
const X=p=>65+(p.step-480)*0.66,Y=n=>260-(n-80)*0.94;
let svg='';
for(let n of [80,140,200,260,296,319]){
 let y=Y(n);svg+='<path stroke="'+(n>=296?'#ce9962':'#405574')+'" stroke-dasharray="5 4" d="M62 '+y+'H1030"/><text x="2" y="'+(y+4)+'">'+(n==296?'A ':n==319?'B ':'')+n+'</text>'}
svg+='<polyline stroke="#7ae6cd" fill="none" stroke-width="3" points="'+pts.map(p=>X(p)+','+Y(p.total)).join(' ')+'"/>';
pts.forEach((p,i)=>{svg+='<circle onclick="show('+i+')" cx="'+X(p)+'" cy="'+Y(p.total)+'" r="5" fill="#7ae6cd"/><text text-anchor="middle" x="'+X(p)+'" y="286">'+p.step+'</text>'});
el('chart').innerHTML=svg;
function show(i){let p=pts[i];el('detail').textContent='第 '+p.step+' 轮　通过 '+p.total+'/327　累计用时 '+(p.cumulative/60).toFixed(1)+' 分钟'+(i?'　新增 '+p.gains+' 条，退步 '+p.losses+' 条':'')}
show(pts.length-1);
function draw(){
 let g=el('group').value,q=el('search').value.toLowerCase(),m=el('compare').selectedIndex;
 let out=items.filter(r=>(g=='全部'||r[0]==g)&&r.slice(0,3).join(' ').toLowerCase().includes(q)&&[true,r[9]>=8&&r[4]<8,r[9]<8&&r[4]>=8,(r[8]>=8)!=(r[9]>=8),r[9]<8][m]);
 el('stats').textContent='筛选 '+out.length+' 条　'+['A','B','C480','C1080','C1680','C1800','C1920'].map((t,i)=>t+' 通过 '+out.filter(r=>r[i+3]>=8).length).join('　');
 el('rows').replaceChildren();for(let r of out){let tr=el('rows').insertRow();r.forEach((x,i)=>{let c=tr.insertCell();c.textContent=x;if(i>=3)c.className=x>=8?'ok':'no'})}
}
for(let k of ['search','group','compare'])el(k).oninput=draw;draw();
</script></html>"""
    links=''.join(f'<a href="../../../media/recordings/Anon_H1_U451_{key}.mp4">{name}</a>' for key,name in [('delta','两轮变化 6 条'),('fresh','新动作 24 条'),('held','留出 12 条'),('train','训练 12 条')])
    html=html.replace('VIDEO_LINKS',links).replace('POINTS',json.dumps(points)).replace('ITEMS',json.dumps(items,ensure_ascii=False).replace('<',r'\u003c'))
    (D/'review.html').write_text(html,encoding='utf8')
if __name__=='__main__':main()
