"""Link measured evidence, 120Hz telemetry and both frame-verified films."""
from eval470 import U,read,save,digest,np,protocol
from movie444 import archives
from movie443 import MEDIA
from pathlib import Path
import csv,html,json
media=MEDIA/'Anon_H1_U470'
def main():
    qa=read(U/'refs/quality.json')
    data=read(U/'sensors.json')
    measured=[]
    for side in ['original','repaired']:
        folder=U/'paired'/side
        _,p,s,a,h=archives(folder/'eval')
        assert h==data['results'][side]['hashes']
        assert all(s[k]==v for k,v in protocol(folder).items())
        measured.append(s)
    assert len(qa)==22 and len(data['files'])==44
    assert all(digest(U/name)==sha for name,sha in data['files'].items())
    for k,q in qa.items():
        assert q['passed'] and digest(Path(q['path']))==q['ref_hash'] and digest(Path(q['source']))==q['source_hash']
    clips={}
    videos={}
    for name in ['train','held']:
        m=read(U/('render_'+name)/'audit.json')
        assert m['models']==[s['model'] for s in measured]
        assert m['hashes']==data['results']['repaired']['hashes'] and m['baseline']==data['results']['original']['hashes']
        assert m['sha256']==digest(media/(name+'.mp4')) and m['resolution']==[1280,720] and m['fps']==30
        videos[name]=dict(sha256=m['sha256'],frames=m['frames'],clips=len(m['timeline']))
        for segment in m['timeline']:
            key=segment['key']
            assert key not in clips and len(segment['columns'])==4
            clips[key]=(name,segment['start']/30)
    assert set(clips)==set(p)
    report=dict(qa_hash=digest(U/'refs/quality.json'),policy=measured[0]['model'],videos=videos,
        original=digest(U/'paired/original/eval/audit.json'),repaired=digest(U/'paired/repaired/eval/audit.json'),
        sensors=digest(U/'sensors.json'),calibration=digest(U/'calibration/calibration.json'),
        scripts={f.name:digest(f) for f in Path(__file__).parent.glob('*470.py')})
    rows=[]
    for key,(name,start) in clips.items():
        k=key.split('_')[-1];q=qa[k]
        a,b=[s['items'][key] for s in measured]
        rows.append(dict(id=k,group=q['split'],title=q['name'],video=name,start=start,flight=q['new']['air'],
            before_fail=len(q['old']['failed']),after_fail=len(q['new']['failed']),
            before_mm=q['old']['ballistic'],after_mm=q['new']['ballistic'],peak_mm=q['new']['peak_change'],
            old_pass=sum(a['outcomes']),new_pass=sum(b['outcomes']),old_steps=a['steps'],new_steps=b['steps']))
    with (U/'overview.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    style="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>爱音 H1 · U4.7 跳跃修复</title><style>body{max-width:1150px;margin:auto;padding:2%;font:16px/1.6 system-ui;color:#e3ebfa;background:#101b2b}
    a,h1,strong{color:#85ebcf}button{cursor:pointer;border:1px solid #496080;color:#e9f3ff;background:#1d324b;padding:7px 11px;border-radius:6px;margin:3px}
    button:hover,.active{background:#216357}video{width:100%;max-height:65vh}section{overflow:auto}table{width:100%;border-collapse:collapse}td,th{padding:6px;text-align:right;border-bottom:1px solid #385069;white-space:nowrap}td:first-child,th:first-child{text-align:left}tr:hover{background:#213653}
    .metrics{display:flex;flex-wrap:wrap;gap:20px}.metrics div{padding:12px 18px;background:#1b2c44;flex-grow:1}strong{font-size:23px;display:block}small{color:#bad1ec}</style>"""
    top="""<h1>爱音 H1 · 跳跃修复与实测</h1><p>U4.7.0～U4.7.2　/　冻结 U4.6.8 第 480 轮　/　无新增训练</p>
    <div class=metrics><div>离线专项质检<strong>22 / 22</strong></div><div>不可行支撑帧<strong>107 → 0</strong></div>
    <div>实测通过<strong>4 → 4 / 22</strong></div><div>位置通过<strong>63 → 59 / 352</strong></div></div>"""
    detail="""<h2>运行中的 120 Hz 测量</h2><p>高跳配对起跳窗口平均双脚竖直冲量 174.2 → 181.4 N·s，落地窗口 79.4 → 74.2 N·s。仅比较完整覆盖同一窗口的 149 和 32 对位置。没有高跳整段通过。</p>
    <p>测量了求解后关节轴力矩，包含约束作用。隐式驱动器的纯电机力矩不能直接分离。PD 需求、关节投影读数和实际目标角分别记录。</p>"""
    table='<h2>逐条验收</h2><section><table><tr><th>片段<th>分区<th>腾空帧<th>支撑失败帧<th>质心最大偏差 mm<th>通过位置 /16<th>平均步数</tr>'
    for v in rows:
        table+=f"""<tr><td><button onclick="playclip(this,'{v['video']}',{v['start']})">{v['id']}</button>{html.escape(v['title'])}</td>
        <td>{v['group']}<td>{v['flight']}<td>{v['before_fail']} → {v['after_fail']}<td>{v['before_mm']:.2f} → {v['after_mm']:.3f}
        <td>{v['old_pass']} → {v['new_pass']}<td>{v['old_steps']:.1f} → {v['new_steps']:.1f}</tr>"""
    table+='</table></section>'
    for path,src,out in [(media/'index.html','','../../../output/mimicnow_h1/U470/'),(U/'dashboard.html','../../../media/recordings/Anon_H1_U470/','')]:
        player=f"""<p>原始参考　｜　物理修复参考　｜　原版实测　｜　修复实测。显示第一个位置，提前终止时该列定格。</p>
        <video controls preload="metadata" id="movie" src="{src}train.mp4"></video><br>"""
        for name,label in [('train','训练 12 条'),('held','验证与盲测 10 条')]:
            player+=f'<a href="{src}{name}.mp4">{label}</a>　'
            for r in rows:
                if r['video']==name:player+=f"""<button onclick="playclip(this,'{name}',{r['start']})">{r['id']}</button>"""
            player+='<br>'
        links='　'.join(f'<a href="{out}{url}">{text}</a>' for url,text in [('overview.csv','逐条对照'),('refs/quality.json','离线质检'),('substeps.csv','限幅统计'),('joints.csv','分轴测量'),('impulses.csv','配对冲量'),('calibration/calibration.json','标定')])
        js="""<script>function playclip(b,key,t){let v=document.querySelector('video'),url='"""+src+"""'+key+'.mp4';if(v.getAttribute('src')!=url)v.src=url;v.currentTime=t;v.play();v.scrollIntoView({block:'nearest'});document.querySelectorAll('button').forEach(x=>x.classList.toggle('active',x==b))}</script></html>"""
        path.write_text(style+top+player+detail+links+table+js,encoding='utf8')
    save(U/'release.json',report)
    print(videos)
if __name__=='__main__':main()
