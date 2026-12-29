"""Validate local inputs, reference/rollout identity, timelines and both video streams."""
import json,re,subprocess,sys
import numpy as np
from pathlib import Path
from night import ROOT,RUNS,find_ffmpeg
from src.motion_library import MotionLibrary,digest
from src.u4_ik import fk,tensor
from src.spec import convert

def read(p):return json.loads(p.read_text(encoding='utf8'))
def put(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
refs=RUNS/'U4refs'
out=RUNS/'U4eval'
manifest=read(refs/'manifest.json')
result=read(out/'result.json')
probe=read(RUNS/'U4probe/checks.json')
bank=MotionLibrary(refs/'library')
assert len(bank.clips)==len(manifest)==len(result['metrics'])==len(probe['items'])==30
assert digest(RUNS/'U3/U3.pt')==result['sha256']=='7771f9705bc111c306f478f658617d6692ee3512a54418ab0a499384645202e8'
assert digest(refs/'manifest.json')==result['refs_sha256']==probe['manifest']
def ff(*args):
    return subprocess.run([find_ffmpeg(),'-hide_banner','-xerror',*map(str,args)],capture_output=True,check=True)
def group(g):
    ms=result['metrics']
    name='CMU' if g=='C' else '100STYLE'
    src=RUNS/'U4source'/('STYLE' if g=='S' else 'CMU')
    keys=[k for k in ms if k[0]==g]
    assert len(keys)==15
    video=ROOT/'media/recordings'/ms[keys[0]]['video']
    timeline=read(out/(video.stem+'_timeline.json'))
    assert len(timeline)==15
    start=0
    times=[]
    for k,tag in zip(keys,timeline):
        m=ms[k]
        assert tag==m and start==m['video_start'] and m['video']==video.name
        f=manifest[k]
        raw=src/f['original'].get('download_dir','')/f['source']
        if g=='C':raw=raw.with_suffix('.bvh')
        assert digest(raw)==f['original']['sha256']
        assert digest(src/(k+'.npz'))==f['input_hash']
        file=refs/(k+'.npz')
        assert digest(file)==f['ref_hash']==m['ref_hash']
        motion=np.load(file)
        x,c=bank.get(k)
        assert np.array_equal(x,motion['x']) and np.array_equal(c,motion['contact'])
        assert len(x)-1==m['planned']==f['steps']+60
        assert len(probe['items'][k])==5
        assert np.isfinite(motion['poses']).all()
        data=np.load(out/(k+'.npz'))
        poses=data['poses']
        assert np.isfinite(poses).all() and len(poses)==m['steps']
        import torch
        rows=torch.load(out/(k+'.pt'),weights_only=True,map_location='cpu')
        assert torch.equal(rows['s1'][:-1],rows['s'][1:]) and len(rows['s1'])==len(poses)
        assert torch.isfinite(rows['s1']).all() and not rows['term'][:-1].any()
        assert bool(rows['term'][-1])==m['terminated']
        assert np.allclose(convert(tensor(poses[:,data['names'].tolist().index('pelvis'),:3])).numpy(),rows['s1'][:,0,:3].numpy(),atol=1e-5)
        times.extend([start+min(16,m['steps']-1),start+m['steps']-1,start+m['planned']-3])
        start+=m['planned']
    p=ff('-i',video,'-map','0:v','-fps_mode','passthrough','-progress','pipe:1','-f','null','-')
    assert re.search(rb'Video:.*1280x720.*30 fps',p.stderr)
    assert int(re.findall(rb'(?m)^frame=(\d+)',p.stdout)[-1])==start
    for j in range(3):
        expr='+'.join(f'eq(n,{i})' for i in times[j*15:(j+1)*15])
        ff('-y','-i',video,'-vf',f"select='{expr}',scale=320:180,tile=3x5",'-frames:v',1,out/f'{name}_{j}.jpg')
    record=dict(name=video.name,frames=start,measured=sum(ms[k]['steps'] for k in keys),sha256=digest(video),
        passed=[k for k in keys if ms[k]['passed']],completed=[k for k in keys if not ms[k]['terminated']])
    put(out/f'verified_{name}.json',record)
    print(record)
for g in sys.argv[1:]:group(g)
