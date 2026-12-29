from night import ROOT,RUNS,find_ffmpeg
from src.motion_library import digest
import json,re,subprocess,numpy as np
d=RUNS/'U3dance_eval'
result=json.loads((d/'result.json').read_text(encoding='utf8'))
assert digest(RUNS/'U3/U3.pt')==result['sha256']
path=ROOT/'media/recordings/Anon_H1_U3dance.mp4'
slow=path.with_stem(path.stem+'_half')
clips=json.loads((d/(path.stem+'_timeline.json')).read_text())
frames=np.load(d/'actual.npz')['poses']
assert np.isfinite(frames).all() and len(frames)==sum(m['steps'] for m in clips)
sel=[]
samples=[]
for m in clips:
    a=m['video_start']
    b=a+m['steps']-1
    assert m['steps']==result['metrics'][m['label']]['steps']
    sel.append(f'between(n,{a},{b})')
    samples.extend([a+5,b,a+160])
def run(*args):
    return subprocess.run([find_ffmpeg(),'-hide_banner','-xerror',*map(str,args)],capture_output=True,check=True)
run('-n','-i',path,'-vf',"select='"+'+'.join(sel)+"',setpts=N/(15*TB),fps=30,tpad=stop_mode=clone:stop_duration=0.1",'-frames:v',len(frames)*2,'-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',slow)
out={}
for video,n in [(path,sum(m['planned'] for m in clips)),(slow,len(frames)*2)]:
    p=run('-i',video,'-map','0:v','-fps_mode','passthrough','-progress','pipe:1','-f','null','-')
    assert re.search(rb'Video:.*1280x720.*30 fps',p.stderr)
    assert int(re.findall(rb'(?m)^frame=(\d+)',p.stdout)[-1])==n
    out[video.name]=dict(frames=n,sha256=digest(video))
run('-y','-i',path,'-vf',"select='"+'+'.join(f'eq(n,{v})' for v in samples)+"',scale=400:225,tile=3x4",'-frames:v',1,d/'check.jpg')
(d/'verified.json').write_text(json.dumps(out,indent=2))
print(out)
