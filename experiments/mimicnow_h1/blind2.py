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
 ('左脚前迈 18 cm',3,[(0,18,0)],0,30,54),
 ('左脚后迈 13 cm',4,[(0,-13,0)],0,30,54),
 ('左脚外移 14 cm',5,[(0,0,14)],0,30,54),
 ('右脚外移 10 cm',6,[(1,0,-10)],0,30,54),
 ('左脚支撑延长 0.4 秒',1,[(1,0,0)],0,108,54),
 ('右脚支撑延长 0.4 秒',1,[(0,0,0)],0,108,54),
 ('左转 36°',8,[(0,0,0),(1,0,0)],36,30,66),
 ('右转 36°',8,[(1,0,0),(0,0,0)],-36,30,66),
 ('前迈并步 14 cm',7,[(1,14,0),(0,14,0)],0,30,54),
 ('左脚先迈并步 14 cm',7,[(0,14,0),(1,14,0)],0,30,54),
 ('右脚先退两步再并步',7,[(1,-10,0),(0,-20,0),(1,-20,0)],0,30,54),
 ('慢速交替抬膝三次',2,[(0,0,0),(1,0,0),(0,0,0)],0,34,72)]
def fingerprint(x):return hashlib.sha256(x.tobytes()).hexdigest()
def prepare():
    torch.set_num_threads(2)
    for i in range(1,9):assert np.array_equal(generate(i)[0],lib.get('M'+str(i))[0])
    seen={fingerprint(lib.get(k)[0]) for k in lib.clips}
    g=MotionLibrary(root/'U1_holdout_v1/library')
    seen.update(fingerprint(g.get(k)[0]) for k in g.clips)
    cfg=json.loads((old/'library.json').read_text(encoding='utf8'))
    cfg.update(clips=[],usage='U2 holdout, locked before evaluation')
    xs,cs=[],[]
    for i,(name,family,moves,angle,duration,stride) in enumerate(cases,1):
        key=f'H{i:02}'
        ev=[]
        for j,(foot,dx,dy) in enumerate(moves):
            start=42+j*stride
            xy=rotate(rest[foot,:2],np.deg2rad(angle))+np.array([dx,dy])*.01
            ev.append(dict(foot=foot,start=start,end=start+duration,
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
    d=root/'U2_blind/library'
    d.mkdir(parents=True,exist_ok=False)
    np.save(d/'states.npy',np.concatenate(xs))
    np.save(d/'contacts.npy',np.concatenate(cs))
    cfg['files']={k:digest(d/k) for k in ('states.npy','contacts.npy')}
    (d/'library.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    MotionLibrary(d)
    print(digest(d/'library.json'))

if __name__=='__main__':prepare()
