"""Decode and audit the three U4.3.1/U4.3.2 standard-motion movies, then build the offline index."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from accept432 import REPO, ROOT, digest, read, require, verify, write

sys.path.insert(0, str(REPO))
from source.pmx_prototype.ffmpeg_path import find_ffmpeg

MEDIA = REPO / 'media/recordings'
STEM = 'Anon_H1_U432'
POLICY = 'U4.3.1 / U4.3.2'
BANNER = 'ANON   /   Isaac Sim   120 / 30 Hz   ·   两版输出一致'
GROUPS = dict(dev=('开发动作', 'U43dev', 54), new=('留出测试', 'U43blind', 16),
              extra=('扩充训练', 'U43extra', 21))


@lru_cache(None)
def glyphs(text, style):
    """Render only the expected caption mask at the source resolution, accounting for the crop."""
    image = Image.new('L', (320, 32))
    position = dict(label=(4, 17), banner=(160, 17), status=(320, 16))[style]
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16) if style == 'banner' else \
        ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc', 21)
    ImageDraw.Draw(image).text(position, text, font=font, anchor='lm' if style == 'label' else 'mm', fill=255)
    return np.asarray(image) > 127


def mismatch(actual, mask):
    return np.logical_xor(actual, mask).sum((1, 2)) / mask.sum()


def overlay(raw, row, policy=POLICY, banner=BANNER):
    """Check every encoded label and measured/held status, allowing H.264 edge noise."""
    key = row['label']
    n, total = row['steps'], row['planned']
    require(len(raw) == total*98*320, key+' short stream')
    crops = np.frombuffer(raw, np.uint8).reshape(total, 98, 320)
    header = crops[:, :32] > 135
    expected = glyphs(key+'    '+row['name'], 'label')
    code = mismatch(header[:, :, :49], expected[:, :49]).max()
    full = mismatch(header, expected).max()
    top = mismatch(crops[:, 32:64] > 125, glyphs(banner, 'banner')).max()
    require(code < .08 and full < .11 and top < .12, f'{key} header mismatch {code} {full} {top}')
    # The numeric gap, including the number of digits, affects text centring.
    # Compare only the policy and status preceding the timer.
    status = np.full(total, '实测', dtype='U12')
    status[n:] = '已终止 · 定格'
    if n == total:
        status[-1] = '通过' if row['passed'] else '完成 · 未达标'
    worst = 0.
    for text in set(status):
        width = 256 if policy == POLICY else 216
        actual = crops[status == text, 64:96, :width] > (111 if text == '已终止 · 定格' else 117)
        candidates = [glyphs(f'{policy} {text}    0.00 s    骨盆水平偏差 {cm}.0 cm', 'status')
                      for cm in ('0', '10', '100', '1000')]
        errors = np.stack([mismatch(actual, mask[:, :width]) for mask in candidates])
        worst = max(worst, float(errors.min(0).max()))
    require(worst < .14, f'{key} status mismatch {worst}')
    # In the V plane of the 4:2:0 stream, green and orange lie on opposite sides of grey.
    bar = crops[:, 96:].mean(1)
    lengths = np.where(np.arange(total) < n, (bar < 105).sum(1), (bar > 145).sum(1))
    expected_length = np.minimum(np.arange(1, total+1), n)*319/total
    deviation = float(np.max(np.abs(lengths-expected_length)))
    require(deviation <= 4., f'{key} measured length or stop indicator mismatch {deviation}')
    return dict(id=key, index=row['video_start'], measured=n, planned=total, frozen=total-n,
                max_code_error=float(code), max_caption_error=float(full), max_banner_error=float(top),
                max_status_error=worst, max_progress_chroma_error=deviation)


def decode(video, rows, dest, tag, policy=POLICY, banner=BANNER):
    samples = []
    total = 0
    for row in rows:
        require(row['video_start'] == total, row['label']+' video cursor')
        middle = min(row['steps'], row['active_steps'])-1
        require(1 <= middle < row['planned']-1, row['label']+' sample range')
        samples.extend([total+min(16, middle//2), total+middle, total+row['planned']-1])
        total += row['planned']
    expr = '+'.join(f'eq(n,{i})' for i in samples)
    # One full presentation-order decode. Pipe only small individual caption planes
    # to the verifier and let FFmpeg produce a separate set of contact sheets.
    graph = ('[0:v]showinfo=checksum=0,split=5[head][top][bottom][bar][sample];'
             '[head]crop=320:32:16:8,extractplanes=y[label];'
             '[top]crop=320:32:480:8,extractplanes=y[banner];'
             '[bottom]crop=320:32:640:676,extractplanes=y[status];'
             '[bar]crop=640:4:640:664,extractplanes=v[progress];'
             '[label][banner][status][progress]vstack=inputs=4[check];'
             f"[sample]select='{expr}',scale=480:270,tile=3x5[proof]")
    cmd = [find_ffmpeg(), '-n', '-hide_banner', '-xerror', '-nostats', '-threads', '4',
           '-i', str(video), '-filter_complex', graph,
           '-map', '[check]', '-fps_mode', 'passthrough', '-c:v', 'rawvideo', '-pix_fmt', 'gray',
           '-f', 'rawvideo', 'pipe:1', '-map', '[proof]', '-fps_mode', 'passthrough',
           '-q:v', '3', str(dest/f'{tag}_%02d.jpg')]
    with tempfile.TemporaryFile(dir=dest) as err:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                checks = [overlay(proc.stdout.read(row['planned']*98*320), row, policy, banner)
                          for row in rows]
                require(not proc.stdout.read(1), video.name+' unexpected extra frames')
            except BaseException:
                proc.kill()
                proc.wait()
                err.seek(max(0, err.tell()-1000))
                print(err.read().decode(errors='replace'), file=sys.stderr)
                raise
        err.seek(0)
        log = err.read().decode(errors='replace')
    require(proc.returncode == 0, log[-1200:])
    streams = log.split('Stream mapping:')[0]
    require(re.search(r'Video:.*1280x720.*\b30 fps', streams) and 'Audio:' not in streams
            and streams.count('Video:') == 1, video.name+' requires one silent 720p30 video')
    clock = re.search(r'config in time_base: (\d+)/(\d+), frame_rate: 30/1\b', log)
    require(clock, video.name+' missing clock')
    num, den = map(int, clock.groups())
    frames = re.findall(r'\] n:\s*(\d+) pts:\s*(-?\d+) pts_time:\S+\s+duration:\s*(\d+)', log)
    require(len(frames) == total, f'{video.name} decoded {len(frames)} / {total}')
    for i, (index, pts, duration) in enumerate(frames):
        require(int(index) == i and int(pts)*num*30 == i*den and int(duration)*num*30 == den,
                f'{video.name} invalid presentation clock at {i}')
    sheets = sorted(dest.glob(tag+'_*.jpg'))
    require(len(sheets) == (len(rows)+4)//5, video.name+' missing sheets')
    for index, file in enumerate(sheets):
        with Image.open(file) as im:
            require(im.size == (1440, 1350), file.name)
            pixels = np.asarray(im.convert('L'))
            for j in range(min(15, len(samples)-15*index)):
                y, x = j//3*270, j%3*480
                for side in (0, 240):
                    require(pixels[y+22:y+245, x+side+5:x+side+235].std() > 3,
                            file.name+' blank body area')
    return dict(name=video.name, sha256=digest(video), frames=total, fps=30, resolution=[1280, 720],
                measured=sum(r['steps'] for r in rows), passed=sum(r['passed'] for r in rows),
                terminated=[r['label'] for r in rows if r['terminated']], overlay=checks, samples=samples,
                sheets={f.name: digest(f) for f in sheets})


def inputs(run):
    result = read(run/'result.json')
    comparison = read(run/'comparison.json')
    verify(result['files'])
    require(not result['e05_only'] and result['versions'] == ['U431', 'U432'] and
            comparison['result_sha256'] == digest(run/'result.json') and
            comparison['checkpoint_sha256'] == result['sha256'] and
            comparison['script_sha256'] == digest(Path(__file__).with_name('compare432.py')) and
            comparison['max_target_error_rad'] < 5e-5, 'Comparison, policy or code changed')
    sets, order = {}, []
    for tag, (label, subdir, count) in GROUPS.items():
        refs = ROOT / subdir
        manifest = read(refs/'manifest.json')
        keys = sorted(manifest, key=lambda k: ('CSDNEP'.index(k[0]), k)) if tag == 'dev' else sorted(manifest)
        require(len(keys) == count and result['groups'][tag] == keys, tag+' order')
        video = MEDIA / f'{STEM}_{tag}.mp4'
        timeline = run / (video.stem+'_timeline.json')
        rows = read(timeline)
        require(rows == [result['metrics'][k] for k in keys], tag+' timeline')
        require(sum(m['steps'] for m in rows) == comparison['groups'][tag]['equal_forward_steps'], tag+' steps')
        for k, m in zip(keys, rows):
            p, c = result['proof'][k], comparison['clips'][k]
            n = m['steps']
            require(m['label'] == k and m['name'] == manifest[k]['name'] and m['video'] == video.name and
                    m['active_steps'] == manifest[k]['steps'] == m['planned']-60 and
                    0 < n <= m['planned'] and (n == m['planned'] or m['terminated']) and
                    m['passed'] == c['after'] == (not m['fail']) and
                    m['ref_hash'] == manifest[k]['ref_hash'] == digest(refs/(k+'.npz')), k+' labels/frames')
            require(p['active'] == [False, False] and p['forwards'] == [n, n] and p['bitwise_equal_steps'] == n
                    and p['physics_steps'] == 4*n and len(set(p['action_sha256'])) == 1, k+' forward check')
            for suffix, field in [('.pt', 'trace_sha256'), ('.npz', 'poses_sha256')]:
                require(p[field] == c['U431_U432'][field] == digest(run/(k+suffix)), k+' trace')
            with np.load(run/(k+'.npz')) as motion, np.load(refs/(k+'.npz')) as reference:
                require(motion['poses'].shape == (n, 35, 7) and
                        reference['poses'].shape == (m['planned']+1, 35, 7) and
                        set(motion['names']) == set(reference['names']), k+' render frame data')
        sets[tag] = (video, timeline, rows)
        order.extend(keys)
    require(len(set(order)) == 91 and list(result['metrics']) == list(comparison['clips']) == order, 'Index order')
    return sets


def player(sets):
    groups = []
    for tag, (video, _, rows) in sets.items():
        clips = []
        for m in rows:
            verdict = '通过' if m['passed'] else '提前终止' if m['terminated'] else '完成未达标'
            clips.append(dict(id=m['label'], name=m['name'], start=m['video_start'], frames=m['planned'],
                              measured=m['steps'], active=m['active_steps'], passed=m['passed'], verdict=verdict,
                              q=round(m['q_deg'], 2), cm=round(100*m['xy_m'], 2)))
        groups.append(dict(group=tag, name=GROUPS[tag][0], file=video.name,
                           passed=sum(c['passed'] for c in clips), clips=clips))
    serial = json.dumps(groups, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    html = PAGE.replace('@@DATA@@', serial).replace('@@PASS@@', str(sum(g['passed'] for g in groups)))
    index = json.loads(html.split('id="clips">', 1)[1].split('</script>', 1)[0])
    for g in index:
        video, _, rows = sets[g['group']]
        require(g['file'] == video.name and len(g['clips']) == len(rows), 'HTML media link')
        for c, row in zip(g['clips'], rows):
            require((c['id'], c['start'], c['frames'], c['measured'], c['passed']) ==
                    (row['label'], row['video_start'], row['planned'], row['steps'], row['passed']),
                    row['label']+' HTML index')
    return html


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>爱音 H1 · 标准动作复测</title><style>
*{box-sizing:border-box}
body{margin:0;background:#0c1320;color:#f2f5fb;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1570px;margin:auto;padding:28px 3.4vw}
header,nav,.row,.controls,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1,h2,p{margin:0}h1{font-size:clamp(24px,3vw,38px);font-weight:650;letter-spacing:.03em}
h2{font-size:19px}.light,footer,.fine,small{color:#aab9d0}small{font-size:13px}
.brand{color:#8de8d2;font-size:13px;font-weight:650;letter-spacing:.11em}
a{color:#a3d6ff;text-underline-offset:4px}button{font:inherit;color:inherit;background:#19263b;
border:1px solid #2b3c55;padding:7px 15px;border-radius:9px;cursor:pointer}
a:focus-visible,button:focus-visible,input:focus-visible{outline:2px solid #9ad6ff;outline-offset:2px}
nav{justify-content:flex-start;margin:21px 0 15px}nav button{padding:10px 18px}
button:hover,.clip:hover{background:#263854}nav button.selected{border-color:#60d2b9;background:#1e4748;color:#adffe9}
section{display:grid;grid-template-columns:minmax(0,1fr) 350px;gap:18px}
video{background:#050914;width:100%;display:block;aspect-ratio:16/9;border-radius:13px 13px 0 0}
article,aside{background:#121e30;border-radius:14px;border:1px solid #27374f;overflow:hidden}
article{align-self:start}article>div,.toolbar{padding:14px 18px}.controls{border-top:1px solid #26364e}
.controls span{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.fine{margin-top:7px;font-size:14px}.good{color:#87e5c8}.bad{color:#ffc38c}
aside{display:flex;flex-direction:column;min-height:0;position:relative}.toolbar{border-bottom:1px solid #26364e}
.toolbar input[type=search]{font:inherit;width:100%;border-radius:7px;color:#f2f5fb;background:#0d1625;
border:1px solid #41506a;padding:7px 10px;margin-top:10px}input{accent-color:#73d6c4}
#list{height:0;flex:1;overflow-y:auto;scrollbar-color:#3f5675 #111c2c;padding:6px}
.clip{display:grid;grid-template-columns:42px 1fr auto;gap:8px;padding:10px;width:100%;text-align:left;
border:1px solid transparent;background:none;border-radius:7px;align-items:center;font-size:14px}
.clip>b{color:#9db9e0;letter-spacing:.04em}.clip small{display:block;font-variant-numeric:tabular-nums}
.clip em{font-size:12px;font-style:normal}.clip.selected{background:#203d50;border-color:#4e91a3}
.note{margin:18px 0;padding:14px 17px;border-left:3px solid #61cdb5;background:#121e30;border-radius:3px 9px 9px 3px}
footer{font-size:13px;padding-bottom:14px}#links{display:flex;gap:16px}#summary{font-variant-numeric:tabular-nums}
@media(max-width:990px){section{grid-template-columns:1fr}#list{height:370px;flex:none}nav{gap:7px}nav button{padding:7px 9px;font-size:14px}}
</style></head><body><main>
<header><div><div class="brand">ANON H1　 /　 U4.3.1 + U4.3.2</div>
<h1>标准动作复测</h1></div><div><b id="summary">@@PASS@@ / 91 通过</b>　 <a href="Anon_H1_U432_dance.html">查看舞蹈复测 ↗</a></div></header>
<nav id="groups" aria-label="动作分组"></nav>
<section><article>
<video id="screen" controls playsinline preload="metadata" aria-label="左侧参考与右侧实际动作对照"></video>
<div><div class="row"><h2 id="title"></h2><strong id="status"></strong></div><p id="detail" class="fine"></p></div>
<div class="controls"><span><button id="back">上一条</button><button id="next">下一条</button>
<label><input type="checkbox" id="loop"> 单条循环</label></span><a id="source">打开本组视频 ↗</a></div>
</article><aside><div class="toolbar"><div class="row"><b id="count"></b>
<label><input id="failed" type="checkbox"> 只看未通过</label></div>
<input id="search" type="search" placeholder="按编号或动作名称查找" aria-label="筛选本组动作"></div><div id="list"></div></aside></section>
<p class="note">左侧为重定向参考，右侧为 U4.3.1 与 U4.3.2 共享的 Isaac Sim 实测轨迹。两版独立计算每一步的关节目标，输出完全相同，91 条均未触发保护分支。提前终止后，右侧定格，左侧参考继续播放。定格帧不计入实测指标。</p>
<footer><span>爱音对称版 · 物理 120 Hz · 控制 30 Hz · 720p / 30 fps</span>
<span>CMU Graphics Lab · NSF EIA-0196217　 /　 100STYLE · Ian Mason · CC BY 4.0</span></footer>
</main><script type="application/json" id="clips">@@DATA@@</script>
<script>
const el=id=>document.getElementById(id), groups=JSON.parse(el('clips').textContent), video=el('screen');
const all=groups.flatMap(g=>g.clips.map(c=>({...c,owner:g})));
let group=null,current=null,requested=null;
const time=f=>Math.floor(f/1800)+'∶'+String(Math.floor(f/30)%60).padStart(2,'0');
const color=c=>c.passed?'good':'bad';
function selectClip(c){
  if(!c||c===current)return;
  current=c;
  el('title').textContent=c.id+'　'+c.name;
  el('status').textContent=c.verdict; el('status').className=color(c);
  el('detail').textContent='实测 '+c.measured+' / '+c.frames+' 帧　·　关节平均误差 '+c.q.toFixed(2)+'°　·　骨盆平均水平偏差 '+c.cm.toFixed(2)+' cm';
  el('back').disabled=c===all[0];el('next').disabled=c===all[all.length-1];
  const prev=el('list').querySelector('.selected'); if(prev)prev.classList.remove('selected');
  const row=el('clip-'+c.id);
  if(row){row.classList.add('selected');const list=el('list');
    if(row.offsetTop<list.offsetTop+list.scrollTop||row.offsetTop+row.offsetHeight>list.offsetTop+list.scrollTop+list.clientHeight)
      list.scrollTop=row.offsetTop-list.offsetTop-list.clientHeight/3}
}
function renderList(){
  const list=el('list'),query=el('search').value.trim().toLowerCase();
  list.replaceChildren();
  const matching=all.filter(c=>c.owner===group&&(!el('failed').checked||!c.passed)&&(c.id+' '+c.name).toLowerCase().includes(query));
  el('count').textContent='动作目录　'+matching.length+' / '+group.clips.length;
  if(!matching.length)list.textContent='本组没有匹配的动作';
  for(const c of matching){
    const b=document.createElement('button');b.id='clip-'+c.id;b.className='clip'+(current===c?' selected':'');
    const id=document.createElement('b'),name=document.createElement('span'),stamp=document.createElement('small'),badge=document.createElement('em');
    id.textContent=c.id;name.textContent=c.name;stamp.textContent=time(c.start)+' · '+(c.frames/30).toFixed(2)+' 秒';
    name.append(stamp);badge.textContent=c.verdict;badge.className=color(c);b.append(id,name,badge);
    b.onclick=()=>jump(c,true);list.append(b)
  }
}
function seek(){
  if(!requested||video.readyState<1||!video.currentSrc.endsWith('/'+group.file))return;
  const {clip,play}=requested;requested=null;
  video.currentTime=(clip.start+.02)/30;
  if(play)video.play().catch(()=>{});
}
function jump(c,play){
  if(!c)return;
  requested={clip:c,play};
  if(group!==c.owner){
    group=c.owner;video.pause();video.src=group.file;el('source').href=group.file;
    el('search').value='';el('failed').checked=false;
    for(const tab of el('groups').children)tab.classList.toggle('selected',tab.dataset.group===group.group);
    renderList();
  }
  selectClip(c);seek();
}
for(const g of groups){
  const tab=document.createElement('button');tab.textContent=g.name+'　'+g.passed+'/'+g.clips.length;tab.dataset.group=g.group;
  tab.onclick=()=>jump(all.find(c=>c.owner===g),true);el('groups').append(tab);
}
el('search').oninput=el('failed').onchange=renderList;
el('back').onclick=()=>jump(all[all.indexOf(current)-1],true);
el('next').onclick=()=>jump(all[all.indexOf(current)+1],true);
video.addEventListener('loadedmetadata',seek);
function sync(){
  if(requested||!current||video.seeking)return;
  const frame=Math.floor(video.currentTime*30+.001);
  if(el('loop').checked&&!video.paused&&frame>=current.start+current.frames){jump(current,true);return}
  if(frame<current.start||frame>=current.start+current.frames)
    selectClip(all.find(c=>c.owner===group&&frame>=c.start&&frame<c.start+c.frames));
}
video.ontimeupdate=sync;video.onseeked=sync;
video.onended=()=>{if(el('loop').checked)jump(current,true)};
function tick(){if(!video.paused)sync();requestAnimationFrame(tick)}
requestAnimationFrame(tick);
function openHash(){jump(all.find(c=>c.id===location.hash.slice(1).toUpperCase())||all[0],false)}
window.onhashchange=openHash;openHash();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='U432std')
    name = parser.parse_args().run
    require(name.isidentifier() and name.startswith('U432'), 'Unknown run')
    run = ROOT/name
    output, page, sheets = run/'movie_audit.json', MEDIA/(STEM+'.html'), run/'movie_samples'
    for path in (output, page, sheets):
        require(not path.exists(), 'Refusing to overwrite '+str(path))
    sets = inputs(run)
    viewer = player(sets)
    report = dict(script_sha256=digest(Path(__file__)), comparison_sha256=digest(run/'comparison.json'),
                  result_sha256=digest(run/'result.json'), player=page.name, samples_folder=sheets.name,
                  versions=['U431', 'U432'], motions=91, videos={})
    with tempfile.TemporaryDirectory(prefix='verify_', dir=run) as tmp:
        dest = Path(tmp)/'sheets'
        dest.mkdir()
        for tag, (video, timeline, rows) in sets.items():
            report['videos'][tag] = data = decode(video, rows, dest, tag)
            data['timeline_sha256'] = digest(timeline)
            print('DECODED', tag, len(rows), 'motions', data['frames'], 'frames', data['measured'], 'measured', flush=True)
        current = inputs(run)
        require(current == sets and digest(run/'comparison.json') == report['comparison_sha256'], 'Changed inputs')
        report['frames'] = sum(v['frames'] for v in report['videos'].values())
        report['measured'] = sum(v['measured'] for v in report['videos'].values())
        report['passed'] = sum(v['passed'] for v in report['videos'].values())
        require(report['measured'] == read(run/'comparison.json')['groups']['all']['equal_forward_steps'],
                'Total measured frames')
        dest.rename(sheets)
    with page.open('x', encoding='utf8') as f:
        f.write(viewer)
    report['player_sha256'] = digest(page)
    write(output, report)
    print('VERIFIED', output, page)


if __name__ == '__main__':
    main()
