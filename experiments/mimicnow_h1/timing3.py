"""Prepare a sealed motion holdout before running any policy inference."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from src.motion_library import MotionLibrary,digest,validate
from src.mobility import generate,from_events,rotate,load

root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
expected='3d8896e9df28d6d85e328deaaac76b3658dd7254d40fd6eaef5adb0226297286'
model=root/'unified01/U1.pt'
assert digest(model)==expected
old=root/'stage_d_m01/library'
lib=MotionLibrary(old)
data=load()
rest=np.array([data['bodies'][s+'_ankle_roll']['rest'] for s in ('left','right')])
rest[:,2]-=.003
def cases(rows):
    for k,foot,count,duration,stride,*rise in rows:
        events=[]
        for j in range(count):
            a=42+j*stride
            f=(foot+j)%2
            events.append(dict(foot=f,start=a,end=a+duration,xy=rest[f,:2].tolist(),yaw=0.))
            if rise:events[-1]['lift_frames']=rise[0]
        x,f,h,_=from_events(k,data,rest,events)
        c,qa=validate(x,(f,h))
        title=('左' if foot==0 else '右')+('脚抬起' if k==1 else '脚先抬膝')+f' {duration} 帧'
        if count>1:title+=f' × {count} 次，间隔 {stride} 帧'
        if rise:title+=f'，起落各 {rise[0]} 帧'
        yield x,c,dict(name=title,events=events,family=f'M{k}',heading=0,qa=qa)

train={1:[(1,f,1,d,0) for f in (1,0) for d in (88,96,108,120)],
       2:[(2,f,n,d,t) for f in (1,0) for n,d,t in [(3,29,62),(4,30,66),(3,34,72),(3,38,80)]]}
blind=[(1,f,1,d,0) for f in (1,0) for d in (92,102,114)]+[(2,f,n,d,t) for f in (1,0) for n,d,t in [(3,30,63),(4,32,69),(3,36,76)]]
def fingerprint(x):return hashlib.sha256(x.tobytes()).hexdigest()
def prepare(rows,folder,prefix,seen):
    cfg=json.loads((old/'library.json').read_text(encoding='utf8'))
    cfg.update(clips=[],usage=folder)
    xs,cs=[],[]
    for i,(x,c,m) in enumerate(cases(rows),1):
        key=f'{prefix}{i:02}'
        if prefix in ('J','K'):assert fingerprint(x) not in seen
        seen.add(fingerprint(x))
        cfg['clips'].append(dict(id=key,frames=len(x),active_steps=len(x)-61,
            offset=sum(map(len,xs)),sha256=fingerprint(x),**m))
        xs.append(x)
        cs.append(c)
    d=root/folder/'library'
    d.mkdir(parents=True,exist_ok=False)
    np.save(d/'states.npy',np.concatenate(xs))
    np.save(d/'contacts.npy',np.concatenate(cs))
    cfg['files']={k:digest(d/k) for k in ('states.npy','contacts.npy')}
    (d/'library.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    MotionLibrary(d)
    print(digest(d/'library.json'))


if __name__=='__main__':
    torch.set_num_threads(2)
    seen=set()
    for name in ('stage_d_m01','U1_holdout_v1','U2_blind'):
        bank=MotionLibrary(root/name/'library')
        seen.update(fingerprint(bank.get(k)[0]) for k in bank.clips)
    prepare(train[1]+train[2],'U3_train','R',seen)
    prepare(blind,'U3_blind','J',seen)
