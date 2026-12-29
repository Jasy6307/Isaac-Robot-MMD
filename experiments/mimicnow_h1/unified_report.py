"""Check frozen policy provenance and all 22 videos from independent evaluation logs."""
from night import RUNS,ROOT,find_ffmpeg,read
from src.motion_library import digest
import subprocess,json,re
from pathlib import Path
import numpy as np

base=RUNS/'unified01'
model=base/'U1.pt'
sha=digest(model)
assert sha==read(base/'train.json')['sha256']
items=[]
for group,report,keys in [
    ('L','U1_LT/L/result.json',range(6)),
    ('T','U1_LT/T/scores.json',range(1,9)),
    ('M','U1_M/result.json',range(1,9))]:
    path=RUNS/report
    r=read(path)
    assert r['sha256']==sha and Path(r['checkpoint']).resolve()==model.resolve()
    count=0
    for i in keys:
        key=group+str(i)
        m=r['metrics'][key if group=='M' else str(i)]
        items.append(dict(key=key,steps=m['steps'],planned=m['planned'],passed=m['passed']))
        count+=m['steps']
    pose=np.load(path.parent/'actual.npz')['poses']
    assert len(pose)==count and np.isfinite(pose).all()
videos=[]
names=['自然站立','双臂前举与放下','左右挥手与转头','下蹲起立','左右重心转移','交替踏步','30° 浅蹲','75° 深蹲','连续三次下蹲','1.5 倍速踏步','连续十步','下蹲与前举','踏步与挥手','站立、下蹲与踏步']
for group in ['LT','M']:
    dest=ROOT/'media/recordings'/f'Anon_H1_U1_{group}.mp4'
    run=subprocess.run([find_ffmpeg(),'-hide_banner','-xerror','-i',str(dest),'-map','0:v:0',
        '-fps_mode','passthrough','-progress','pipe:1','-f','null','-'],capture_output=True,check=True)
    assert re.search(rb'Video:.*1280x720.*\b30 fps',run.stderr.split(b'Stream mapping:')[0])
    frames=int(re.findall(rb'(?m)^frame=(\d+)',run.stdout)[-1])
    timeline=read(RUNS/('U1_'+group)/(dest.stem+'_timeline.json'))
    selected=[m for m in items if m['key'][0] in group]
    assert [(m['key'],m['steps']) for m in selected]==[(m['label'],m['steps']) for m in timeline]
    assert frames==sum(m['steps'] for m in selected)
    for i,(item,m) in enumerate(zip(selected,timeline)):
        item.update(file=dest.name,start=int(m['start']),name=m['name'] if group=='M' else names[i])
    videos.append(dict(name=dest.name,frames=frames,sha256=digest(dest)))
    # One decoded sample per motion for visual inspection.
    times=[m['start']+min(m['steps']-1,90 if m['label']=='M1' else 56 if group=='M' else m['steps']//3) for m in timeline]
    expr='+'.join(f'eq(n,{i})' for i in times)
    subprocess.run([find_ffmpeg(),'-loglevel','error','-i',str(dest),'-vf',
        f"select='{expr}',scale=320:180,tile=2x{len(times)//2}",'-frames:v','1','-y',str(base/(group+'.jpg'))],check=True)
report=dict(sha256=sha,passed=sum(m['passed'] for m in items),motions=items,videos=videos)
(base/'report.json').write_text(json.dumps(report,indent=2))
print(report['passed'],videos)
template=(ROOT/'experiments/mimicnow_h1/src/unified.html').read_text(encoding='utf8')
(dest.parent/'Anon_H1_U1.html').write_text(template.replace('/*ITEMS*/',json.dumps(items,ensure_ascii=False)),encoding='utf8')
