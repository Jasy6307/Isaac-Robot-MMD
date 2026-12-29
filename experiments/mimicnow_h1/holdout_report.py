"""Recompute all holdout verdicts and check the real-time recording."""
from night import read,RUNS,ROOT,find_ffmpeg
from src.motion_library import MotionLibrary,digest
from src.mobility_checks import score
import torch,json,subprocess,re,numpy as np
from pathlib import Path

d=RUNS/'U1_G'
r=read(d/'result.json')
lib=MotionLibrary(d/'library')
assert digest(d/'library/library.json')=='9b42d109e6a030c0325b3912c6d756784fc80a0f6ed53b55b895544cd27ce0a7'
assert digest(Path(r['checkpoint']))==r['sha256']==read(RUNS/'unified01/train.json')['sha256']
items=[]
video=ROOT/'media/recordings/Anon_H1_U1_G.mp4'
frames=0
samples=[]
for key,c in lib.clips.items():
    m=r['metrics'][key]
    trace=torch.load(d/(key+'.pt'),map_location='cpu',weights_only=True)
    fresh=score(key,trace,lib,family=c['family'],heading=c['heading'])
    assert all(m[k]==v for k,v in fresh.items())
    assert m['start']==frames
    samples.extend([frames+min(56,m['steps']//2),frames+m['steps']-1])
    frames+=m['steps']
    items.append(dict(key=key,file=video.name,**m))
    print(key,m['name'],m['steps'],m['planned'],m['fail'],round(m['mix'],3))
poses=np.load(d/'actual.npz')['poses']
assert len(poses)==frames and np.isfinite(poses).all()
run=subprocess.run([find_ffmpeg(),'-hide_banner','-xerror','-i',str(video),'-map','0:v:0',
    '-fps_mode','passthrough','-progress','pipe:1','-f','null','-'],capture_output=True,check=True)
assert re.search(rb'Video:.*1280x720.*\b30 fps',run.stderr.split(b'Stream mapping:')[0])
assert frames==int(re.findall(rb'(?m)^frame=(\d+)',run.stdout)[-1])
assert read(d/(video.stem+'_timeline.json'))==list(r['metrics'].values())
expr='+'.join(f'eq(n,{i})' for i in samples)
subprocess.run([find_ffmpeg(),'-loglevel','error','-i',str(video),'-vf',
    f"select='{expr}',scale=288:162,tile=4x6",'-frames:v','1','-y',str(d/'frames.jpg')],check=True)
html=(Path(__file__).parent/'src/unified.html').read_text(encoding='utf8')
html=html.replace('U1 统一策略','U1 未见动作测试').replace('U1 物理复测','U1 未见动作').replace('训练参考回归测试。控制参数由整段参考生成，尚未验证未见动作。','冻结 U1，首次测试 12 条新参考。未通过的动作保留实测帧，提前终止后直接切换。')
html=html[:html.index('<footer>')]+'<footer><a href="Anon_H1_U1_G.mp4">完整实测视频</a>'+html[html.index('</footer>'):]
html=html.replace('/*ITEMS*/',json.dumps(items,ensure_ascii=False)).replace('if(index+1<clips.length)','if(false)')
(video.with_suffix('.html')).write_text(html,encoding='utf8')
(d/'verification.json').write_text(json.dumps(dict(frames=frames,passed=sum(m['passed'] for m in items),video=digest(video),checkpoint=r['sha256'],samples=samples),indent=2))
print('frames',frames)
