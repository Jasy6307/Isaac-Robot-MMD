"""Generate the offline U4.4.3 comparison page from the plan, summary and verified acceptance audit."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "output/mimicnow_h1/U443"
RECORDINGS = ROOT / "media/recordings/Anon_H1_U443"
VERSIONS = {"old": ("existing", 0), "fix": ("existing", 1), "raw": ("added", 0), "new": ("added", 1)}


def require(test, message):
    if not test:
        raise ValueError(message)


def href(file):
    """Local links stay relative to index.html when the repository is moved."""
    path = Path(file)
    require(path.is_absolute(), f"Expected absolute local path: {file}")
    try:
        return quote(Path(os.path.relpath(path, RUN)).as_posix(), safe="/-_.")
    except ValueError:  # An input archived on another drive.
        return path.as_uri()


def packet(plan, summary, audit, videos):
    require(audit["verified"] and summary["model"] == audit["model"]
            and summary["repetitions"] == audit["repetitions"] == 16
            and summary["physics_hz"] == 120 and summary["control_hz"] == 30
            and summary["hold_steps"] == 60, "Wrong acceptance protocol")
    require(set(plan) == set(summary["items"]) == set(audit["items"]) and plan, "Mismatched action IDs")
    pairs = {}
    for key, ref in plan.items():
        require(re.fullmatch(r"[\w-]+", key), "Invalid ID")
        row, check = summary["items"][key], audit["items"][key]
        movie = row["movie"]
        require(ref["ref_hash"] == row["ref_hash"] == check["ref_hash"]
                and movie["sha256"] == check["sha256"] and ref["group"] == row["group"] == check["group"]
                and ref["name"] == row["name"] == check["name"] and row["slot"] == check["slot"], key+" identity")
        passed, steps, causes = check["outcomes"], check["durations"], check["reasons"]
        require(len(passed) == len(steps) == len(causes) == 16 and passed == row["outcomes"] and
                steps == row["durations"] and row["planned"] == check["planned"] == movie["planned"]
                and movie["passed"] == check["first"] == bool(passed[0]) and movie["fail"] == causes[0]
                and steps[0] == movie["steps"] and math.isclose(sum(passed)/16, row["pass_rate"]),
                key+" counts or first replica")
        require(all(bool(v) == (not f) and 0 < n <= row["planned"]
                    and (n == row["planned"] or "termination" in f) for v, n, f in zip(passed, steps, causes)),
                key+" termination or outcome")
        prefix, _, suffix = key.partition("_")
        if prefix not in VERSIONS or not suffix:
            family, side, suffix, prefix = "solo", 1, key, "solo"
        else:
            family, side = VERSIONS[prefix]
        pair = pairs.setdefault((family, suffix), dict(id=suffix, name=ref["name"], slot=check["slot"], cols=[None,None]))
        require(pair["slot"] == check["slot"] and not pair["cols"][side], key+" not matched by location")
        if side:
            pair["name"] = ref["name"]
        pair["cols"][side] = dict(key=key, version=prefix, group=ref["group"], name=ref["name"],
            total=row["planned"], count=sum(passed), first=bool(passed[0]), steps=steps, causes=causes,
            stop=sum("termination" in f for f in causes), finish=sum("finish" in f for f in causes),
            tracking=sum("tracking" in f for f in causes), xy=100*row["xy"], q=row["q"],
            ref=href(ref["path"]), file="./eval/"+quote(key)+".npz")
    require(all(re.fullmatch(r"[\w-]+", v) for v in videos), "Expected video basenames without extension")
    return dict(model=summary["model"], checkpoint=href(summary["checkpoint"]), pairs=list(pairs.values()),
                recordings=href(RECORDINGS)+"/", videos=[[v,href(RECORDINGS/(v+".mp4"))] for v in videos])


def render(videos):
    docs = [(RUN / f).read_bytes() for f in ("eval_plan.json", "eval/summary.json", "eval/audit.json")]
    plan, summary, audit = [json.loads(b.decode("utf-8-sig")) for b in docs]
    require(hashlib.sha256(docs[0]).hexdigest() == summary["plan"] == audit["plan"]
            and hashlib.sha256(docs[1]).hexdigest() == audit["summary"], "Plan or summary changed after audit")
    data = packet(plan, summary, audit, videos)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return TEMPLATE.replace("/*SNAPSHOT*/", raw.replace("<", "\\u003c").replace("&", "\\u0026"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="*", default=[], help="Optional MP4 basenames already present in Anon_H1_U443")
    parser.add_argument("--check", action="store_true", help="Verify the snapshot without publishing")
    args = parser.parse_args()
    html = render(args.videos)
    if args.check:
        print("SNAPSHOT OK", len(html))
        return
    out = RUN / "index.html"
    with out.open("x", encoding="utf8") as f:
        f.write(html)
    print("VERIFIED", out)


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>爱音 H1 · U4.4.3 动作验收</title>
<style>
:root{color-scheme:dark;--text:#eef6ff;--hint:#a6b9d0;--line:#2a3f53;--good:#6de2c5;--bad:#ffa697;--blue:#a9c9ff}
*{box-sizing:border-box}body{margin:0;background:#0c1420;color:var(--text);font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1380px;margin:auto;padding:24px clamp(12px,3vw,40px) 40px}
h1,h2,p{margin:0}h1{font-size:24px}h2{font-size:16px}small,.hint,footer,label{color:var(--hint);font-size:13px}
header,nav,.wrap,.between,.summary,.steps,footer{display:flex;gap:9px 14px;align-items:center;flex-wrap:wrap}
header,.between,.summary{justify-content:space-between}nav{gap:8px 16px}
a{color:var(--blue);text-underline-offset:3px}button,input,select{font:inherit;color:var(--text);background:#192b40;padding:7px 10px;border:1px solid #37506b;border-radius:7px;max-width:100%}
summary,select,button{cursor:pointer}button:hover,select:hover{border-color:var(--good)}
button:disabled{opacity:.4;cursor:default}:focus-visible{outline:2px solid var(--good);outline-offset:3px}
.filters{display:grid;gap:10px;grid-template-columns:1.4fr repeat(5,minmax(115px,1fr)) auto;align-items:end;margin:18px 0 14px}
.filters>*{min-width:0}.filters input,.filters select{display:block;font-size:14px;width:100%;margin-top:4px}
.totals{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:12px}
.stat,details{background:#142235;border:1px solid var(--line);border-radius:11px;min-width:0}
.stat{padding:12px 16px}.stat b{display:block;font-size:23px}
.good{color:var(--good)}.bad{color:var(--bad)}.blue{color:var(--blue)}
#list{display:grid;gap:11px;margin:11px 0}
details{overflow:hidden}summary{list-style:none;padding:12px 16px}summary::-webkit-details-marker{display:none}
summary:hover{background:#18293d}summary strong{color:var(--blue);margin-right:9px}
.open:after{content:"详情 ＋"}details[open] .open:after{content:"收起 −"}
.twins{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:10px}
.col{display:block;padding:9px 12px;border-radius:7px;background:#0e1928;min-width:0}
.col.active{box-shadow:inset 3px 0 var(--good)}.col b{font-size:16px}
.bar{height:4px;background:#33465e;display:block;margin:6px 0;border-radius:3px;overflow:hidden}
.bar i{height:4px;display:block;background:currentColor}
.inside{padding:0 16px 13px}.inside .twins{margin:0}.inside .col{background:#192c42}
.hint{margin:7px 0}.steps{gap:4px;margin:8px 0}.steps span{padding:3px 4px;min-width:29px;text-align:center;background:#23394e;border-radius:4px;font-size:12px}
.pager{display:flex;gap:10px;align-items:center;justify-content:center}
#empty{padding:24px;text-align:center}.summary{overflow-wrap:anywhere}footer{margin-top:18px}
@media(max-width:1120px){.filters{grid-template-columns:repeat(4,1fr)}.filters label:first-child{grid-column:span 2}}
@media(max-width:760px){.filters,.totals{grid-template-columns:1fr 1fr;gap:7px}.twins{grid-template-columns:1fr;gap:7px}summary{padding:10px}.inside{padding:0 10px 11px}.stat{padding:9px 12px}.stat b{font-size:20px}h1{font-size:20px}main{padding-top:15px}.col{padding:8px 10px}}
</style>
<main>
<header>
 <div><h1>爱音 H1 · U4.4.3 动作验收</h1><small>冻结 L　·　每版 16 个匹配位置　·　物理 120 Hz　控制 30 Hz</small></div>
 <nav id="links"><a href="./eval_plan.json">评估计划</a><a href="./eval/summary.json">实测汇总</a><a href="./eval/audit.json">验收核对</a></nav>
</header>
<section class="filters" id="filters">
 <label>搜索<input id="query" type="search" placeholder="动作编号、名称或分组"></label>
 <label>动作组<select id="group"><option value="">全部组别</option></select></label>
 <label>筛选对象<select id="side"><option value="">新版优先</option><option value="left">仅旧版</option><option value="right">仅新版</option></select></label>
 <label>验收结果<select id="status"><option value="">全部结果</option><option value="good">通过 ≥ 8 次</option><option value="bad">失败 ＞ 8 次</option><option value="all">全部通过</option><option value="any">含失败</option><option value="none">全部失败</option><option value="first">首次通过</option><option value="miss">首次失败</option></select></label>
 <label>失败原因<select id="reason"><option value="">全部原因</option><option value="stop">提前终止</option><option value="finish">收尾未达标</option><option value="tracking">跟踪超差</option></select></label>
 <label>通过率变化<select id="diff"><option value="">不限</option><option value="up">提升</option><option value="down">下降</option><option value="even">持平</option><option value="gain">未通过 → 通过</option><option value="loss">通过 → 未通过</option><option value="solo">无对照</option></select></label>
 <button id="clear">重置</button>
</section>
<div id="totals" class="totals"></div>
<div class="between"><span id="count" role="status"></span>
 <label>排序 <select id="order"><option value="index">计划顺序</option><option value="drop">下降最多</option><option value="gain">提升最多</option><option value="worst">通过最少</option><option value="stop">终止最多</option><option value="finish">收尾失败最多</option></select></label>
</div>
<p class="hint">绿色边线标出筛选对象。在选定组内优先显示新版，无新版时使用旧版。通过率按动作等权计算，达到 8/16 计作多数通过。旧新差值只统计成对动作。</p>
<p class="hint">终止、收尾、跟踪按发生次数计，同一次可能有多种失败原因。录像对应首次实测。点开动作可查看各次结果和本地轨迹。</p>
<section id="list"></section>
<div class="pager"><button id="prev">上一页</button><small id="page"></small><button id="next">下一页</button></div>
<footer id="footer"></footer>
</main>
<script type="application/json" id="snapshot">/*SNAPSHOT*/</script>
<script>
'use strict'
const $=id=>document.getElementById(id),data=JSON.parse($('snapshot').textContent)
const versions={old:'历史参考',fix:'修复参考',raw:'初版参考',new:'新版参考',solo:'单独条目'}
const groups={retained:'原有动作',historical:'历史留出',train:'训练候选',validation:'验证候选',blind:'盲测候选'}
const reasons={termination:'终止',tracking:'跟踪',finish:'收尾'}
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const a=(href,label)=>'<a href="'+esc(href)+'">'+esc(label)+'</a>'
const group=g=>{
 const category=g.toLowerCase().split(/[^a-z]+/).find(k=>Object.hasOwn(groups,k))
 return category?groups[category]+' · '+g:g
}
const cols=data.pairs.flatMap(p=>p.cols.filter(Boolean))
const options=(id,keys,fn)=>[...new Set(keys)].forEach(k=>$(id).add(new Option(fn(k),k)))
options('group',cols.map(c=>c.group),group)
options('side',cols.map(c=>c.version),k=>versions[k]+' · '+k)
$('links').insertAdjacentHTML('beforeend',a(data.recordings,'录像目录')+data.videos.map(([k,url])=>a(url,k+' ↗')).join(''))
$('footer').innerHTML=a(data.checkpoint,'冻结权重')+'<small> SHA256　'+esc(data.model.slice(0,16))+'…</small><small>每段计划含 60 步保持，终止帧之后不计分。</small>'
const perPage=24,percent=x=>(100*x).toFixed(2)+'%'
const mean=values=>values.reduce((x,y)=>x+y,0)/values.length
const delta=p=>p.cols.every(Boolean)?p.cols[1].count-p.cols[0].count:null
const change=n=>n==null?'无匹配对照':'<b class="'+(n>0?'good':n<0?'bad':'')+'">'+(n>0?'+':'')+(n*100/16).toFixed(2)+' 个百分点</b>'
let current=0
function focus(pair){
 const side=$('side').value,[left,right]=pair.cols
 if(!side){
  const g=$('group').value
  return g?[right,left].find(c=>c?.group===g):right||left
 }
 return side==='left'?left:side==='right'?right:pair.cols.find(c=>c?.version===side)
}
function match(p,q){
 const c=focus(p),[l,r]=p.cols
 if(!c||($('group').value&&c.group!==$('group').value))return false
 if(q&&!p.cols.some(v=>v&&[v.key,v.name,v.group,p.id].join(' ').toLowerCase().includes(q)))return false
 const ok={'':true,good:c.count>=8,bad:c.count<8,all:c.count===16,none:c.count===0,any:c.count<16,first:c.first,miss:!c.first}
 if(!ok[$('status').value]||($('reason').value&&c[$('reason').value]===0))return false
 const d=delta(p)
 return {'':true,up:d>0,down:d<0,even:d===0,gain:d!==null&&l.count<8&&r.count>=8,loss:d!==null&&l.count>=8&&r.count<8,solo:d===null}[$('diff').value]
}
function mainColumn(c,selected,idx){
 if(!c)return '<span class="col hint">未提供'+(idx?'新版':'旧版')+'数据</span>'
 const color=idx?'good':'blue'
 return '<span class="col'+(c===selected?' active':'')+'"><span class="between"><span class="'+color+'">'+
  esc(c.key)+'　'+versions[c.version]+'</span><b class="'+(c.count>=8?'good':'bad')+'">'+c.count+'/16　'+percent(c.count/16)+'</b></span>'+
  '<span class="bar"><i class="'+color+'" style="width:'+c.count*6.25+'%"></i></span>'+
  '<span class="between"><span>终止 '+c.stop+'　收尾 '+c.finish+'　跟踪 '+c.tracking+'</span><small>首次'+(c.first?'通过':'失败')+'</small></span>'+
  '<small>平均骨盆误差 '+c.xy.toFixed(2)+' cm　关节误差 '+c.q.toFixed(2)+'°</small></span>'
}
function detail(c){
 if(!c)return '<div></div>'
 return '<div class="col"><div class="between"><b>'+esc(c.key)+'　'+esc(c.name)+'</b><span>'+
  a(c.ref,'参考 NPZ')+'　'+a(c.file,'实测 NPZ')+'</span></div><div class="hint">'+esc(group(c.group))+
  '　·　计划 '+(c.total-60)+' 步动作和 60 步保持</div><div class="steps">'+
  c.causes.map((fail,i)=>{
    const label=fail.length?fail.map(k=>reasons[k]||k).join('＋'):'通过'
    return '<span class="'+(fail.length?'bad':'good')+'" title="第 '+(i+1)+' 次　'+c.steps[i]+' / '+c.total+' 步">'+(i+1)+' '+esc(label)+' · '+c.steps[i]+'</span>'
  }).join('')+'</div></div>'
}
function card(p){
 const c=focus(p),id=p.cols.filter(Boolean).map(v=>v.key)
 return '<details'+(id.includes(location.hash.slice(1))?' open':'')+'><summary><span class="summary"><span><strong>'+
  esc(p.id)+'</strong>'+esc(p.name)+'　<small>'+esc(group(c.group))+'</small></span><span class="wrap">'+change(delta(p))+
  '<small class="open"></small></span></span><span class="twins">'+p.cols.map((v,i)=>mainColumn(v,c,i)).join('')+
  '</span></summary><div class="inside"><div class="twins">'+p.cols.map(detail).join('')+'</div>'+
  '<p class="hint">依次列出重复序号、判定和实测步数。'+a('#'+encodeURIComponent(c.key),'定位 '+c.key)+'</p></div></details>'
}
function stat(name,value,note){
 return '<div class="stat"><small>'+name+'</small><b>'+value+'</b><small>'+note+'</small></div>'
}
function render(){
 const q=$('query').value.trim().toLowerCase(),order=$('order').value
 const matched=data.pairs.filter(p=>match(p,q)),chosen=matched.map(focus),both=matched.filter(p=>delta(p)!==null)
 const n=matched.length
 const sum=key=>chosen.reduce((s,c)=>s+c[key],0)
 const blank='—'
 $('totals').innerHTML=stat('筛选对象通过率',n?percent(sum('count')/(n*16)):blank,sum('count')+' / '+n*16+' 次通过')+
  stat('多数通过的动作',chosen.filter(c=>c.count>=8).length+' / '+n,'每版至少 8 次通过')+
  stat('提前终止 / 收尾失败',sum('stop')+' / '+sum('finish'),'累计次数，按筛选对象统计')+
  stat('配对平均变化',both.length?change(mean(both.map(delta))):blank,both.length+' 对　·　提升 '+both.filter(p=>delta(p)>0).length+'　下降 '+both.filter(p=>delta(p)<0).length)
 if(order!=='index')matched.sort((a,b)=>{
  if(['drop','gain'].includes(order)){
   const x=delta(a),y=delta(b)
   if(x===null||y===null)return Number(x===null)-Number(y===null)
   return order==='drop'?x-y:y-x
  }
  return order==='worst'?focus(a).count-focus(b).count:focus(b)[order]-focus(a)[order]
 })
 const pages=Math.ceil(n/perPage)
 current=Math.max(0,Math.min(current,pages-1))
 $('count').textContent='匹配 '+n+' / '+data.pairs.length+' 个动作　·　共 '+cols.length+' 份参考与实测'
 $('list').innerHTML=n?matched.slice(current*perPage,(current+1)*perPage).map(card).join(''):'<p id="empty">没有匹配的动作，请调整筛选条件。</p>'
 $('page').textContent=pages?(current+1)+' / '+pages+' 页':'无结果'
 $('prev').disabled=!current;$('next').disabled=current+1>=pages
}
function fresh(){current=0;render()}
function reset(){
 for(const id of ['side','reason','diff','status','query','group'])$(id).value=''
 $('order').value='index'
}
function go(){
 const key=location.hash.slice(1),c=cols.find(c=>c.key===key)
 if(c){reset();$('query').value=c.key;$('side').value=c.version}
 fresh()
}
$('filters').onchange=$('query').oninput=$('order').onchange=fresh
$('clear').onclick=()=>{reset();fresh()}
function turn(d){current+=d;render();$('count').scrollIntoView({block:'start'})}
$('prev').onclick=()=>turn(-1);$('next').onclick=()=>turn(1)
window.addEventListener('hashchange',go)
go()
</script></html>'''


if __name__ == "__main__":
    main()
