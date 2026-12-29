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
# Targets are absolute offsets from each foot's neutral point, in cm.
cases=[
 ('右脚前迈 15 cm',3,[(1,15,0)],0),
 ('右脚后迈 16 cm',4,[(1,-16,0)],0),
 ('左脚外移 9 cm',5,[(0,0,9)],0),
 ('右脚外移 15 cm',6,[(1,0,-15)],0),
 ('换侧单脚支撑',1,[(0,0,0)],0),
 ('左脚先抬膝四次',2,[(0,0,0),(1,0,0)]*2,0),
 ('原地左转 30°',8,[(0,0,0),(1,0,0)],30),
 ('原地右转 30°',8,[(1,0,0),(0,0,0)],-30),
 ('右脚斜前迈',3,[(1,16,-8)],0),
 ('左脚斜后迈',4,[(0,-14,7)],0),
 ('前迈后并步',7,[(1,17,0),(0,17,0)],0),
 ('后退两步再并步',7,[(0,-12,0),(1,-24,0),(0,-24,0)],0)]
def fingerprint(x):return hashlib.sha256(x.tobytes()).hexdigest()
def prepare():
    torch.set_num_threads(2)
    for i in range(1,9):assert np.array_equal(generate(i)[0],lib.get('M'+str(i))[0])
    seen={fingerprint(lib.get(k)[0]) for k in lib.clips}
    cfg=json.loads((old/'library.json').read_text(encoding='utf8'))
    cfg.update(clips=[],usage='Frozen U1 procedural holdout v1',checkpoint_sha256=expected)
    xs,cs=[],[]
    for i,(name,family,moves,angle) in enumerate(cases,1):
        key=f'G{i:02}'
        ev=[]
        for j,(foot,dx,dy) in enumerate(moves):
            start=42+j*(54 if family==7 else 66)
            xy=rotate(rest[foot,:2],np.deg2rad(angle))+np.array([dx,dy])*.01
            ev.append(dict(foot=foot,start=start,end=start+(96 if family==1 else 30),
                           xy=xy.tolist(),yaw=float(np.deg2rad(angle))))
        x,f,h,_=from_events(family,data,rest,ev)
        c,qa=validate(x,(f,h))
        assert fingerprint(x) not in seen
        seen.add(fingerprint(x))
        cfg['clips'].append(dict(id=key,name=name,frames=len(x),active_steps=len(x)-61,
            offset=sum(map(len,xs)),events=ev,family='M'+str(family),heading=angle,qa=qa,sha256=fingerprint(x)))
        xs.append(x)
        cs.append(c)
        print(key,name,len(x)-1)
    d=root/'U1_holdout_v1/library'
    d.mkdir(parents=True,exist_ok=False)
    np.save(d/'states.npy',np.concatenate(xs))
    np.save(d/'contacts.npy',np.concatenate(cs))
    cfg['files']={k:digest(d/k) for k in ('states.npy','contacts.npy')}
    (d/'library.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    MotionLibrary(d)
    print(digest(d/'library.json'))

if __name__=='__main__':prepare()
