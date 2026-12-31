"""Build local clip navigation and check hashes against audited runs."""
from eval473 import *
from movie443 import MEDIA
from html import escape
import csv
out=MEDIA/'Anon_H1_U473'
lock=read(U/'lock.json')
pool=read(U/'pool.json')
assert digest(U/'pool.json')==lock['screen']
sensors=read(U/'sensors.json')
for file,h in sensors['hashes'].items():assert digest(U/file)==h
items={a:read(U/'final'/a/'eval/summary.json')['items'] for a in ARMS}
with (U/'comparison.csv').open(encoding='utf-8-sig') as f:
    results={(r['variant'],r['id']):r for r in csv.DictReader(f)}
assert len(results)==280
html=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>爱音 · 跳跃对照</title>
<style>body{background:#101b2b;color:#deeafb;font:16px/1.6 system-ui;max-width:1080px;margin:auto;padding:1rem}video{width:100%;max-height:55vh;background:black;display:block}header{position:sticky;top:0;background:#101b2b;padding:.6rem 0}table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #344763;text-align:left;padding:.5rem}a,button{color:#8bf1cc}button{background:#203650;cursor:pointer;border:0;font:inherit}strong{color:#fea}tr:hover{background:#243853}</style>
<h1>爱音 · 跳跃控制器对照</h1>
<p>冻结 U4.6.8　/　120 Hz 物理　/　30 Hz 控制　/　每条 16 个位置</p>
<header><video controls muted preload="metadata" src="CMU.mp4"></video>
原版　·　前馈　·　软限幅　·　叠加　｜　首个位置实测，提前终止的列定格。<br>
<a href="#CMU">CMU</a>　<a href="#100STYLE">100STYLE</a>　<a href="#prior">旧动作</a>　点击编号播放，表内每格为<strong>通过位置数 / 离地位置数</strong>，均以 16 为分母。</header>
<p>离地要求主腾空窗口内双脚总垂向力连续 6 个子步低于 10 N，且双脚最低点峰值超过 1 cm。常规通过与离地为独立指标。</p>''']
seen=set()
for group in ('CMU','100STYLE','prior'):
    proof=read(U/('render_'+group+('_full' if group=='CMU' else ''))/'audit.json')
    assert proof['sha256']==digest(out/(group+'.mp4'))
    for arm in ARMS:
        assert proof['arms'][arm]==sensors['arms'][arm]['hashes']
    html.append(f'<h2 id="{group}" style="scroll-margin-top:67vh">{group} · <a href="{group}.mp4">独立视频</a></h2><table><tr><th>播放</th><th>来源与动作</th><th>原版</th><th>前馈</th><th>软限幅</th><th>叠加</th></tr>')
    frame=0
    for entry in proof['timeline']:
        k=entry['key'];v=lock['plan'][k]
        assert k not in seen and v['group']==group and entry['start']==frame
        seen.add(k)
        name=escape(v['name'])
        html.append(f"""<tr><td><button onclick="playClip('{group}.mp4',{frame/30:.6f})">{k.split('_')[-1]}</button></td><td>{name}</td>""")
        for a in ARMS:
            r=results[a,k]
            n=int(r['success'])
            assert n==sum(items[a][k]['outcomes'])
            html.append(f'<td>{n} / {r["clear"]}</td>')
        html.append('</tr>')
        frame+=entry['frames']
    assert frame==proof['frames']
    print(group,len(proof['timeline']),frame,round(frame/30,2))
    html.append('</table>')
assert seen==set(lock['plan'])
html.append("""<script>function playClip(src,t){let v=document.querySelector('video');if(v.getAttribute('src')!==src)v.src=src;v.currentTime=t;v.play()}</script></html>""")
(out/'index.html').write_text(''.join(html),encoding='utf8')
