"""Check frozen policy provenance and timing videos from independent evaluation logs."""
from night import RUNS,ROOT,find_ffmpeg,read
from src.motion_library import digest
import subprocess,json,re
from pathlib import Path
import numpy as np

import sys
prefix=sys.argv[1]
assert prefix.isidentifier()
base=RUNS/prefix
model=base/'U3.pt'
sha=digest(model)
assert sha==read(base/'train.json')['sha256']
items=[]
for group,report,keys in [
    ('L','U1_LT/L/result.json',range(6)),
    ('T','U1_LT/T/scores.json',range(1,9)),
    ('M','U1_M/result.json',range(1,9)),
    ('G','U1_G/result.json',range(1,13)),
    ('H','U1_H/result.json',range(1,13)),
    ('J','U1_J/result.json',range(1,13)),
    ('K','U1_K/result.json',range(1,9))]:
    path=RUNS/report.replace('U1_',prefix+'_')
    r=read(path)
    assert r['sha256']==sha and Path(r['checkpoint']).resolve()==model.resolve()
    count=0
    for i in keys:
        key=group+(f'{i:02}' if group in 'GHJK' else str(i))
        m=r['metrics'][key if group in 'MGHJK' else str(i)]
        items.append(dict(key=key,steps=m['steps'],planned=m['planned'],passed=m['passed']))
        count+=m['steps']
    pose=np.load(path.parent/'actual.npz')['poses']
    assert len(pose)==count and np.isfinite(pose).all()
videos=[]
names=['自然站立','双臂前举与放下','左右挥手与转头','下蹲起立','左右重心转移','交替踏步','30° 浅蹲','75° 深蹲','连续三次下蹲','1.5 倍速踏步','连续十步','下蹲与前举','踏步与挥手','站立、下蹲与踏步']
for group in ['H','J','K']:
    dest=ROOT/'media/recordings'/f'Anon_H1_{prefix}_{group}.mp4'
    run=subprocess.run([find_ffmpeg(),'-hide_banner','-xerror','-i',str(dest),'-map','0:v:0',
        '-fps_mode','passthrough','-progress','pipe:1','-f','null','-'],capture_output=True,check=True)
    assert re.search(rb'Video:.*1280x720.*\b30 fps',run.stderr.split(b'Stream mapping:')[0])
    frames=int(re.findall(rb'(?m)^frame=(\d+)',run.stdout)[-1])
    timeline=read(RUNS/(prefix+'_'+group)/(dest.stem+'_timeline.json'))
    selected=[m for m in items if m['key'][0] in group]
    assert [(m['key'],m['steps']) for m in selected]==[(m['label'],m['steps']) for m in timeline]
    assert frames==sum(m['steps'] for m in selected)
    assert [m['start'] for m in timeline]==np.cumsum([0]+[m['steps'] for m in selected[:-1]]).tolist()
    for i,(item,m) in enumerate(zip(selected,timeline)):
        item.update(file=dest.name,start=int(m['start']),name=m['name'] if group in 'MGHJK' else names[i])
    videos.append(dict(name=dest.name,frames=frames,sha256=digest(dest)))
    # One decoded sample per motion for visual inspection.
    times=[m['start']+min(m['steps']-1,90 if m['label']=='M1' else 56 if group in 'MGHJK' else m['steps']//3) for m in timeline]
    expr='+'.join(f'eq(n,{i})' for i in times)
    subprocess.run([find_ffmpeg(),'-loglevel','error','-i',str(dest),'-vf',
        f"select='{expr}',scale=272:153,tile=2x{len(times)//2}",'-frames:v','1','-y',str(base/(group+'.jpg'))],check=True)
report=dict(sha256=sha,passed=sum(m['passed'] for m in items),motions=items,videos=videos)
(base/'report.json').write_text(json.dumps(report,indent=2))
print(report['passed'],videos)
print([(m['key'],m['steps']) for m in items if not m['passed']])
template=(ROOT/'experiments/mimicnow_h1/src/unified.html').read_text(encoding='utf8')
template=template.replace('U1','U3').replace('训练参考回归测试。控制参数由整段参考生成，尚未验证未见动作。','H 为开发集，J 为时长与节奏盲测，K 为起落速度盲测。未通过的片段保留实际终止帧。')
template=template.replace("if(file!==data.at(-1).file)go(data.findIndex(x=>x.file!==file),true)","const next=data.findLastIndex(x=>x.file===file)+1;if(next<data.length)go(next,true)")
template=template.replace("if(active===i)return","if(active===i)return").replace("i===j))","i===j));nav.children[i].scrollIntoView({block:'nearest'})")
template=template[:template.index('<footer>')]+'<footer>'+'　'.join(f'<a href="{v["name"]}">{g} 视频</a>' for g,v in zip(('H','J','K'),videos))+template[template.index('</footer>'):]
template=template.replace("data.filter(x=>x.passed).length+' / '+data.length+' 通过'","'H 回归 '+data.slice(0,12).filter(x=>x.passed).length+'/12　J 盲测 '+data.slice(12,24).filter(x=>x.passed).length+'/12　K '+data.slice(24).filter(x=>x.passed).length+'/8'")
(dest.parent/f'Anon_H1_{prefix}.html').write_text(template.replace('/*ITEMS*/',json.dumps(items[34:],ensure_ascii=False)),encoding='utf8')
