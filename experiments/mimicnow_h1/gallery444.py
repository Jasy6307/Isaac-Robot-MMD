"""Build media/recordings/Anon_H1_U444/index.html after the nine audited films exist.

python experiments/mimicnow_h1/gallery444.py --check
python experiments/mimicnow_h1/gallery444.py

The player needs only its local HTML and the nine MP4s. No server, fetched data or CDN.
"""
import argparse
import json
from pathlib import Path

import movie444 as movie
from audit444 import EVAL, GUARDS, cohort
from render44 import MEDIA, digest, read, require
from report444 import paired


FOLDER = MEDIA / "Anon_H1_U444"
RENDER = movie.WORK / "render"
MODES = {"compare": ((0, 1), (None, 1), (1, 1), (1, 0)),
         "matrix": ((0, 0), (1, 0), (0, 1), (1, 1))}


def versions(key, meta):
    a, b = ("raw_", "new_") if meta["pilot"] else ("old_", "fix_")
    return a+key, b+key


def check_timeline(proof, ids, mode, manifest, archives):
    """Join every visible column back to the first measured replica or to its reference."""
    require([t["key"] for t in proof["timeline"]] == ids, "Unexpected chapter order")
    start, captures, samples, seen = 0, 0, [], set()
    chapters = []
    for cut in proof["timeline"]:
        key = cut["key"]
        meta = manifest[key]
        pair = versions(key, meta)
        columns = cut["columns"]
        require(len(columns) == 4 and cut["start"] == start and cut["corrected"] == meta["corrected"],
                key+" chapter offset or version")
        origin = None
        for c, (policy, version) in zip(columns, MODES[mode]):
            name = pair[version]
            _, plan, summary, checked, _ = archives[policy if policy is not None else 1]
            row, audit = summary["items"][name], checked["items"][name]
            take = row["movie"]
            require(c["key"] == name and c["planned"] == row["planned"] == audit["planned"]
                    and row["ref_hash"] == plan[name]["ref_hash"] == audit["ref_hash"]
                    == meta["ref_hash" if version else "previous_hash"], name+" edited reference")
            if policy is None:
                require(c["kind"] == "ref" and c["controller"] is None and c["passes"] is None
                        and c["steps"] == c["planned"], name+" invalid target column")
                continue
            role = ("baseline", "adapted")[policy]
            token = role + "/" + name
            item = proof["items"][token]
            require(token not in seen and c["kind"] == "actual" and c["controller"] == role
                    and item["ref_hash"] == row["ref_hash"] and item["slot"] == row["slot"] == audit["slot"]
                    and all(item[k] == v for k, v in take.items()) and item["sha256"] == audit["sha256"]
                    and c["steps"] == item["steps"] == audit["durations"][0]
                    and item["passed"] == audit["first"] and item["fail"] == audit["reasons"][0]
                    and c["passes"] == sum(audit["outcomes"]) == item["passes"],
                    token+" trajectory, order or verdict mismatch")
            if origin is None:
                origin = item["origin"]
            require(origin == item["origin"], token+" unmatched position")
            seen.add(token)
        n = max(c["planned"] for c in columns)
        counts = [c["steps"] for c in columns]
        require(cut["frames"] == n and all(c["frozen_frames"] == n-c["steps"] for c in columns),
                key+" invalid hold or freeze length")
        samples.extend([start, start+min(n-2, n//2, min(counts)), start+n-1])
        chapters.append(dict(id=key, start=start, end=start+n))
        captures += max(counts)
        start += n
    require(set(proof["items"]) == seen and proof["frames"] == start and proof["captures"] == captures
            and proof["samples"] == samples, "Incomplete viewport captures, samples or footage")
    return chapters


def recording(name, ids, manifest, archives):
    mode = "compare" if name == "compare" else "matrix"
    path = FOLDER / (name+".mp4")
    audit = RENDER / name / "audit.json"
    proof = read(audit)
    baseline, result = archives
    require(proof["script"] == digest(Path(movie.__file__)) and proof["shared"] == digest(Path(movie.film.__file__))
            and proof["manifest"] == digest(movie.MANIFEST) and proof["mode"] == mode,
            name+" changed renderer or manifest")
    require(proof["hashes"] == result[4] and proof["baseline_hashes"] == baseline[4]
            and proof["baseline_model"] == baseline[2]["model"] and proof["model"] == result[2]["model"],
            name+" changed evaluations")
    require(proof["fps"] == 30 and proof["resolution"] == [1280, 720] and proof["audio"] is False
            and proof["hold_steps"] == 60 and proof["replica"] == 0 and Path(proof["file"]) == path
            and digest(path) == proof["sha256"], name+" wrong video or mismatched decode audit")
    chapters = check_timeline(proof, ids, mode, manifest, archives)
    print("VERIFIED", name, len(chapters), "motions", proof["frames"], "frames", flush=True)
    return dict(file=path.name, chapters=chapters, frames=proof["frames"], sha256=proof["sha256"],
                audit=digest(audit))


def motion(key, meta, baseline, result):
    rows = []
    for name in versions(key, meta):
        # Replay the report's common-prefix measurement directly from both hashed trajectories.
        metrics = paired(result[0], name, meta, result[1], baseline[3], result[3])
        for tag, source in zip(("a_", "b_"), (baseline, result)):
            item = source[3]["items"][name]
            require(len(item["outcomes"]) == 16 and item["outcomes"] == source[2]["items"][name]["outcomes"],
                    name+" count mismatch")
            rows.append(dict(p=metrics[tag+"passes"], ran=metrics[tag+"complete"],
                             tilt=metrics[tag+"paired_tilt_deg"], twist=metrics[tag+"paired_twist_deg_first"],
                             xy=metrics[tag+"paired_xy_cm"], q=metrics[tag+"paired_q_deg"],
                             causes=item["reasons"][0], n=item["durations"][0], total=item["planned"],
                             fails=item["failure_counts"]))
    return dict(id=key, name=meta["name"], pilot=meta["pilot"], corrected=meta["corrected"],
                source=meta["source"], dataset=meta["original"]["dataset"], rows=rows)


def snapshot():
    _, manifest, _ = cohort()
    parts = movie.split(manifest)
    ids = sum(parts, [])
    baseline, result = movie.archives(movie.BASE), movie.archives(EVAL)
    require(baseline[2]["model"] == movie.BASE_MODEL != result[2]["model"] and result[3]["baseline"] == GUARDS,
            "Unmatched baseline or unchanged controller")
    keys = {name for k in ids for name in versions(k, manifest[k])}
    require(keys == set(result[1]) == set(result[2]["items"]) == set(result[3]["items"])
            and len(keys) == 222 and result[3]["trajectories"] == 3552, "Incomplete evaluation")
    layout = {"compare": movie.OVERVIEW, **{f"matrix_{i:02d}": group for i, group in enumerate(parts, 1)}}
    films = {name: recording(name, selection, manifest, (baseline, result)) for name, selection in layout.items()}
    ordered = [c["id"] for f, v in films.items() if f != "compare" for c in v["chapters"]]
    require(ordered == ids and len(set(ordered)) == 111 and set(movie.OVERVIEW) <= set(ids), "Volume coverage")
    items = [motion(k, manifest[k], baseline, result) for k in ordered]
    return dict(films=films, items=items, baseline=baseline[2]["model"], model=result[2]["model"],
                audits=[baseline[4]["audit"], result[4]["audit"]])


def page(data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return TEMPLATE.replace("/*DATA*/", raw.replace("<", "\\u003c").replace("&", "\\u0026"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Verify all inputs and build the page in memory")
    args = cli.parse_args()
    html = page(snapshot())
    if args.check:
        print("VERIFIED 111 motions, 9 films, in-memory gallery")
        return
    target = FOLDER / "index.html"
    with target.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(html)
    require(target.read_text(encoding="utf8") == html, "Failed gallery readback")
    print("PUBLISHED", target)


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>爱音 H1 · 姿态适配回放</title>
<style>
:root{color-scheme:dark;--base:#0c1320;--surface:#121e30;--line:#2a3951;--muted:#a1b3ce;--bright:#f0f5ff;--mint:#79ead2;--red:#ffad99;--blue:#aecbff}
*{box-sizing:border-box}html{background:var(--base);color:var(--bright);font:14px/1.5 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
body{max-width:1712px;padding:18px clamp(12px,2.2vw,36px) 40px;margin:auto}h1,h2,h3,p{margin:0}
h1{font-size:22px;letter-spacing:.03em}h2{font-size:18px}h3{font-size:15px}small,.hint{color:var(--muted);font-size:12px}
.row,header,.tools,.between,.switch,footer{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header,.between{justify-content:space-between}header{margin-bottom:15px;gap:12px}
.badge{border:1px solid #3b5564;color:var(--mint);font-weight:600;letter-spacing:.04em;padding:3px 8px;border-radius:6px;font-size:12px}
.stats{display:flex;gap:12px 20px;flex-wrap:wrap}.stats>div{border-left:1px solid var(--line);padding-left:16px}.stats b{font-size:18px;margin-left:6px}.stats small{display:block}
button,input,select{font:inherit;border:1px solid var(--line);background:#19283e;border-radius:7px;color:inherit;padding:7px 11px;min-width:0;max-width:100%}
button,select,summary{cursor:pointer}button:disabled{cursor:default;opacity:.4}
button:hover:not(:disabled),select:hover{border-color:#5178a0}button[aria-pressed=true]{color:var(--base);background:var(--mint);font-weight:650}
:focus-visible{outline:2px solid var(--mint);outline-offset:2px}
a{color:var(--blue);text-underline-offset:3px;text-decoration-thickness:1px}
main{display:grid;grid-template-columns:minmax(0,1fr) clamp(305px,24vw,385px);gap:16px;align-items:start}
.panel,aside{background:var(--surface);border:1px solid var(--line);border-radius:13px;min-width:0;overflow:hidden}
.pad{padding:13px 16px}.player{background:#040811;position:relative;width:100%;aspect-ratio:16/9}
video{display:block;width:100%;height:100%;background:#040811}
.switch{gap:6px}.switch button,.tools button,.tools select{font-size:13px}.tools{justify-content:space-between}
.tools a{font-size:13px}.activeTitle{display:flex;flex-direction:column;gap:3px}.activeTitle strong{color:var(--mint);margin-right:10px}
.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;text-align:right;width:100%;white-space:nowrap}
th,td{padding:9px clamp(6px,.85vw,15px);border-top:1px solid var(--line)}th{font-size:12px;color:var(--muted);font-weight:500}
th:first-child,td:first-child{text-align:left}td b{font-weight:650}td small{margin-left:6px}tr:nth-child(even){background:#16283b}
.yes{color:var(--mint)}.no{color:var(--red)}.quiet{color:var(--muted)}.note{font-size:12px;color:var(--muted);line-height:1.75}
.note p+p{margin-top:4px}.note b{color:var(--bright)}#issue{padding:8px 16px;color:var(--red)}#issue:empty{display:none}
aside{position:sticky;top:10px;max-height:calc(100vh - 22px);display:flex;flex-direction:column}
.filters{display:grid;grid-template-columns:1fr 1.3fr;gap:9px;margin:10px 0}.filters input,.wide{grid-column:1/-1}
.filters>*{width:100%;font-size:13px}.clear{border:0;padding:0;background:none;color:var(--blue);font-size:12px}
#list{border-top:1px solid var(--line);overflow:auto;scrollbar-color:#37516c transparent;min-height:90px;overscroll-behavior:contain}
.entry{display:grid;grid-template-columns:52px minmax(0,1fr) auto;gap:2px 7px;align-items:center;padding:12px 14px;background:transparent;
  width:100%;border:0;border-left:3px solid transparent;border-radius:0;text-align:left;border-bottom:1px solid var(--line)}
.entry b{color:var(--blue);font-size:14px}.entry span{overflow-wrap:anywhere}.entry small{grid-column:2/-1}
.entry:hover{background:#192c43}.entry[aria-current=true]{background:#193344;border-left-color:var(--mint)}.entry[aria-current=true] b{color:var(--mint)}
.entry:focus-visible{outline-offset:-3px}.entry em{font-style:normal;font-weight:650;font-size:13px}
footer{padding:14px 2px;justify-content:space-between;font-size:12px;color:var(--muted)}footer code{color:var(--blue)}
#volumes{display:flex;flex-wrap:wrap;gap:9px}
@media(max-width:1080px){main{grid-template-columns:minmax(0,1fr) 295px;gap:10px}.pad{padding:10px 12px}.entry{padding:10px}.stats{gap:8px}.stats>div{padding-left:10px}}
@media(max-width:880px){main{grid-template-columns:minmax(0,1fr)}aside{position:static;max-height:62vh}h1{font-size:19px}h2{font-size:16px}.stats b{font-size:15px}.stats>div{padding-left:7px}.stats{gap:10px}body{padding-top:12px}}
</style>
<header>
 <div><div class="row"><h1>爱音 H1 · 姿态适配回放</h1><span class="badge">U4.4.4b</span></div>
 <small>基线 L → 适配 L　·　动作通过数　·　每版 16 个场景位置</small></div>
 <div id="stats" class="stats"></div>
</header>
<main>
 <section class="panel">
  <div class="pad between">
   <div class="activeTitle"><h2 id="title"></h2><small id="subtitle"></small></div>
   <div class="switch"><button id="overview">总览 12 段</button><button id="matrix">四列实测</button></div>
  </div>
  <div class="player"><video id="v" controls muted playsinline preload="metadata" aria-label="爱音动作对比录像"></video></div>
  <div id="issue" role="alert"></div>
  <div class="pad tools">
   <div class="row"><button id="prev">上一条</button><button id="again">重播本段</button><button id="next">下一条</button>
    <select id="flow" aria-label="播放方式"><option value="auto">连续播放</option><option value="loop">单段循环</option><option value="stop">单段暂停</option></select>
   </div>
   <div class="row"><small id="position"></small><a id="open" target="_blank" rel="noopener">打开本卷</a></div>
  </div>
  <div class="scroll"><table>
   <thead><tr><th>参考与策略</th><th>通过次数</th><th>跑完</th><th>水平误差</th><th>关节误差</th><th>骨盆倾角差</th><th>前臂扭转差</th><th>首次结果</th></tr></thead>
   <tbody id="measurements"></tbody>
  </table></div>
  <div class="pad note"><p id="layout"></p><p id="failures"></p>
   <p>每条至少 8/16 次通过即达标。画面为首个位置的实测回放，终止或提前结束的列会定格。末尾保持 2 秒。</p>
   <p>误差按同一参考下两策略共同执行的步段计算。骨盆倾角差取局部重力向量夹角，前臂扭转差只统计首个位置双臂平均绝对误差。画面显示当帧骨盆倾角与两侧前臂较大的绝对扭转角。</p>
  </div>
 </section>
 <aside>
  <div class="pad">
   <div class="between"><h3>动作目录</h3><button id="clear" class="clear">清空筛选</button></div>
   <div class="filters">
    <input id="query" type="search" placeholder="搜索编号、动作名、来源" aria-label="搜索编号、动作名、来源">
    <select id="group" aria-label="动作组"><option value="">全部动作</option><option value="pilot">先导 24 条</option><option value="retained">既有 87 条</option><option value="overview">精选 12 条</option></select>
    <select id="status" aria-label="验收筛选">
     <option value="">全部结果</option><option value="pass">新版通过</option><option value="fail">新版未通过</option>
     <option value="gain">新版转为通过</option><option value="loss">新版转为失败</option><option value="old">原参考未通过</option>
     <option value="drop">原参考通过数下降</option><option value="early">新版曾提前终止</option>
     <option value="track">新版曾跟踪超限</option><option value="end">新版曾收尾失败</option>
    </select>
   </div>
   <div class="between"><small id="count" role="status"></small><small>新版通过次数 · 基线 → 适配</small></div>
  </div>
  <div id="list"></div>
 </aside>
</main>
<footer><div id="volumes"></div><span id="identity"></span></footer>
<script id="data" type="application/json">/*DATA*/</script>
<script>
'use strict'
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent), v=$('v')
const esc=x=>String(x).replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]))
const labels={termination:'提前终止',tracking:'跟踪超限',finish:'收尾失败'}
const tone=n=>n>=8?'yes':'no', short=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0')
const all=new Map(data.items.map(i=>[i.id,i])), matrix=new Map(), overview=new Map()
const films=Object.entries(data.films)
for(const [key,film] of films)for(const ch of film.chapters){
 const part={...ch,key,film}
 if(key==='compare')overview.set(ch.id,part)
 else matrix.set(ch.id,part)
}
const display=part=>part.key==='compare'?'总览':'第 '+Number(part.key.slice(-2))+' 卷'
const chosen=(id,show)=>show&&overview.has(id)?overview.get(id):matrix.get(id)
const counts=(pilot,side,label)=>{
 const group=data.items.filter(i=>i.pilot===pilot), passes=j=>group.filter(i=>i.rows[j].p>=8).length
 return '<div><small>'+label+'</small>'+passes(side)+' →<b>'+passes(side+1)+'</b> / '+group.length+'</div>'
}
$('stats').innerHTML=counts(false,0,'既有 · 原参考')+counts(false,2,'既有 · 新参考')+
 counts(true,0,'先导 · 基础 IK')+counts(true,2,'先导 · 新参考')
$('volumes').innerHTML=films.map(([key,f],i)=>'<a target="_blank" rel="noopener" href="'+esc(f.file)+'">'+
 (i?'卷 '+i:'总览')+'</a>').join('')
$('identity').innerHTML='权重 SHA-256　<code title="'+esc(data.baseline)+'">'+esc(data.baseline.slice(0,10))+
 '</code> → <code title="'+esc(data.model)+'">'+esc(data.model.slice(0,10))+'</code>　·　720p 30 fps'
let current=null, parts=[], busy=false, loading=0, blocked=false
function matches(i){
 const [a,b,c,d]=i.rows, g=$('group').value, s=$('status').value
 if(g==='overview'&&!overview.has(i.id)||g==='pilot'&&!i.pilot||g==='retained'&&i.pilot)return false
 const hay=[i.id,i.name,i.source,i.dataset].join(' ').toLowerCase()
 if(!$('query').value.trim().toLowerCase().split(/\s+/).every(q=>hay.includes(q)))return false
 return {'':true,pass:d.p>=8,fail:d.p<8,gain:d.p>=8&&c.p<8,loss:d.p<8&&c.p>=8,old:b.p<8,
         drop:b.p<a.p,early:d.fails.termination,track:d.fails.tracking,end:d.fails.finish}[s]
}
function queue(){
 return current.key==='compare'?Array.from(overview.values()).filter(ch=>matches(all.get(ch.id))):parts
}
function controls(){
 const list=queue(), index=list.indexOf(current)
 $('next').disabled=!list.length||index===list.length-1
 $('prev').disabled=index<=0
}
function list(){
 const selected=data.items.filter(matches)
 parts=selected.map(i=>matrix.get(i.id))
 $('count').textContent=selected.length+' / 111 条'
 const order=current.key==='compare'?[...overview.keys(),...matrix.keys()]:[...matrix.keys()]
 $('list').innerHTML=Array.from(new Set(order)).filter(id=>parts.includes(matrix.get(id))).map(id=>{
   const i=all.get(id), [,,before,after]=i.rows
   return '<button class="entry" data-id="'+esc(i.id)+'" aria-current="'+(id===current.id)+'"><b>'+
      esc(id)+'</b><span>'+esc(i.name)+'</span><em class="'+tone(after.p)+'">'+before.p+' → '+after.p+
      '</em><small>'+(i.pilot?'先导':'既有')+' · '+display(matrix.get(id))+
      (overview.has(id)?' · 精选':'')+(i.corrected?' · 已校时':'')+'</small></button>'
 }).join('')||'<p class="pad quiet">无匹配动作，请调整搜索或筛选条件。</p>'
 controls()
}
function select(part){
 const show=part.key==='compare', changed=!current||show!==(current.key==='compare')
 current=part
 const i=all.get(part.id), rows=i.rows, prev=i.pilot?'基础 IK':'原参考'
 if(changed)list()
 $('overview').setAttribute('aria-pressed',show)
 $('matrix').setAttribute('aria-pressed',!show)
 $('title').innerHTML='<strong>'+esc(i.id)+'</strong>'+esc(i.name)
 $('subtitle').textContent=(i.pilot?'先导动作':'既有动作')+'  ·  '+i.dataset+' / '+i.source+
    (i.corrected?'  ·  新版已校时重选，时间窗有变':'')
 $('position').textContent=display(part)+'　'+short(part.start/30)+' 起　'+((part.end-part.start)/30).toFixed(2)+' 秒'
 $('open').href=part.film.file+'#t='+(part.start/30).toFixed(4)
 $('measurements').innerHTML=rows.map((r,n)=>{
   const status=r.causes.map(x=>labels[x]).join('、')||'通过'
   return '<tr><td>'+(n<2?prev:'新参考')+' · '+(n%2?'<b>适配 L</b>':'基线 L')+
    '</td><td class="'+tone(r.p)+'">'+(r.p>=8?'通过':'未通过')+'　<b>'+r.p+'/16</b></td><td>'+r.ran+'/16</td><td>'+r.xy.toFixed(2)+
    ' cm</td><td>'+r.q.toFixed(2)+'°</td><td>'+r.tilt.toFixed(2)+'°</td><td>'+r.twist.toFixed(2)+
    '°</td><td class="'+(r.causes.length?'no':'yes')+'">'+esc(status)+'<small>'+r.n+'/'+r.total+' 步</small></td></tr>'
 }).join('')
 $('layout').innerHTML='<b>从左到右　</b>'+(show?'基线 L 跟踪新参考、新版目标、适配 L 跟踪新参考、适配 L 跟踪'+prev+
    '。':'前两列跟踪'+prev+'，后两列跟踪新参考。每对左为基线 L，右为适配 L。')
 const failures=Object.keys(labels).map(k=>labels[k]+' '+(rows[3].fails[k]||0)+' 次')
 $('failures').textContent='适配 L 跟踪新参考　'+failures.join('　')+'。同次失败原因可能重叠。'
 for(const b of $('list').querySelectorAll('button')){
   const active=b.dataset.id===part.id
   b.setAttribute('aria-current',active)
   if(active){
      const box=$('list').getBoundingClientRect(), pos=b.getBoundingClientRect()
      if(pos.top<box.top||pos.bottom>box.bottom)$('list').scrollTop+=pos.top-box.top-(box.height-pos.height)/2
   }
 }
 controls()
 try{history.replaceState(null,'','#'+(show?'compare/':'')+part.id)}catch(e){}
}
function jump(part,play=true,offset=0){
 const same=current&&current.key===part.key&&v.readyState>=1&&!v.error
 const ticket=++loading
 v.pause(); busy=true; blocked=false; $('issue').textContent=''
 select(part)
 const seek=()=>{
   if(ticket!==loading)return
   if(Math.abs(v.duration*30-part.film.frames)>.5){
      busy=false; $('issue').textContent='本地影片时长与验收记录不一致，请核对文件。'; return
   }
   v.currentTime=(part.start+offset+0.05)/30
   busy=false
   if(play)v.play().catch(e=>{if(ticket===loading&&e.name!=='AbortError')$('issue').textContent='请按视频播放键继续。'})
 }
 v.onloadedmetadata=null
 if(same)seek()
 else {v.onloadedmetadata=seek;v.src=part.film.file;v.load()}
}
function next(step){
 const seq=queue(), n=seq.indexOf(current)+step
 if(seq[n])jump(seq[n])
}
function advance(){
 if(busy||blocked||v.seeking||!current)return
 const seq=queue(), target=seq[seq.indexOf(current)+1], flow=$('flow').value
 if(flow==='loop')return jump(current)
 if(flow==='stop'||!target){
   blocked=true; v.pause()
   if(!v.ended)v.currentTime=(current.end-.5)/30
   return
 }
 if(target.key===current.key&&target.start===current.end)select(target)
 else jump(target)
}
function sync(){
 if(!busy&&!v.paused&&!v.seeking&&current&&v.currentTime*30>=current.end)advance()
}
v.onseeked=()=>{
 if(busy||!current)return
 const f=Math.min(current.film.frames-1,Math.floor(v.currentTime*30+.0001))
 const part=current.film.chapters.find(c=>c.start<=f&&f<c.end)
 if(part&&part.id!==current.id)select(chosen(part.id,current.key==='compare'))
}
v.onplay=()=>{blocked=false;$('issue').textContent=''}
v.onended=()=>{if(v.ended)advance()}
v.onerror=()=>{busy=false;$('issue').textContent='无法读取本地影片，请确认九个 MP4 与播放页在同一目录。'}
v.ontimeupdate=sync
if('requestVideoFrameCallback' in v){
 const update=()=>{sync();v.requestVideoFrameCallback(update)}
 v.requestVideoFrameCallback(update)
}
$('prev').onclick=()=>next(-1);$('next').onclick=()=>next(1);$('again').onclick=()=>jump(current)
$('matrix').onclick=()=>jump(matrix.get(current.id))
$('overview').onclick=()=>jump(overview.get(current.id)||overview.values().next().value)
$('list').onclick=e=>{
 const b=e.target.closest('button')
 if(b)jump(chosen(b.dataset.id,current.key==='compare'))
}
for(const id of ['query','group','status'])$(id).oninput=list
$('query').onkeydown=e=>{
 if(e.key==='Enter'&&parts.length){
   const entry=parts.find(c=>c.id===$('query').value.trim().toUpperCase())||parts[0]
   jump(chosen(entry.id,current.key==='compare'))
 }
}
$('clear').onclick=()=>{for(const id of ['query','group','status'])$(id).value='';list()}
function entry(){
 const hash=location.hash.slice(1), id=hash.split('/').pop().toUpperCase()
 jump(all.has(id)?chosen(id,hash.startsWith('compare/')):overview.values().next().value,false)
}
window.addEventListener('hashchange',entry)
entry()
</script></html>'''


if __name__ == "__main__":
    main()
