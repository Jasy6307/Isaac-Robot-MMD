"""Select independent CMU recordings from the Bruce Hahne BVH conversion.

Download only named trials from the public mirror. No CMU website crawling.
Run with --download to fetch missing assets; without flags, only local files are read.
"""
from pathlib import Path
from hashlib import sha256
import json
import sys
import urllib.request
import numpy as np
from scipy.spatial.transform import Rotation

out = Path(__file__).resolve().parents[2]/'output/mimicnow_h1/U4source/CMU'
base = 'https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/'
selections = [
    ('02_06','弯腰捞起抬臂'), ('77_01','四处张望'), ('143_30','伸展打哈欠'),
    ('15_08','水平绕前臂'), ('15_06','前倾伸手'), ('144_22','向左伸手'),
    ('144_24','向右伸手'), ('144_15','左转伸手'), ('13_26','挥手指挥'),
    ('49_19','展臂单脚平衡'), ('77_09','俯身闪避'), ('83_33','向右侧步后返回'),
    ('69_16','原地转身'), ('132_01','展臂平衡行走'), ('16_19','步行右转九十度')
]

def get(rel):
    path = out/Path(rel).name
    if not path.exists() and '--download' in sys.argv:
        with urllib.request.urlopen(base+rel, timeout=45) as r:
            body=r.read()
        if not body or (path.suffix=='.bvh' and not body.startswith(b'HIERARCHY')):
            raise ValueError('Invalid data: '+rel)
        with path.open('xb') as f:
            f.write(body)
    return path.read_bytes()

def parse(body):
    lines=body.decode('ascii').splitlines()
    end=lines.index('MOTION')
    dur=float(lines[end+2].split(':')[1])
    assert abs(1/dur-120)<.01
    count=int(lines[end+1].split(':')[1])
    raw=np.fromstring(' '.join(lines[end+3:]),sep=' ').reshape(count,-1)
    # Bruce Hahne added a single T pose before the actual performance.
    raw=raw[1::4]
    joints={}
    basis={}
    stack=[]
    col=0
    for s in lines[1:end]:
        items=s.strip().split()
        if not items: continue
        key=items[0]
        if key in ('ROOT','JOINT','End'):
            stack.append(None if key=='End' else items[1])
        elif key=='}':
            stack.pop()
        elif key=='OFFSET' and stack[-1] is not None:
            offset=np.array(items[1:],float)
        elif key=='CHANNELS':
            joint=stack[-1]
            channels=items[2:]
            if len(stack)==1:
                assert channels[:3]==['Xposition','Yposition','Zposition']
                joints[joint]=raw[:,col:col+3]+offset
                col+=3
                channels=channels[3:]
            else:
                parent=stack[-2]
                joints[joint]=joints[parent]+basis[parent]@offset
            assert channels==['Zrotation','Yrotation','Xrotation']
            rot=Rotation.from_euler('ZYX',raw[:,col:col+3],degrees=True).as_matrix()
            basis[joint]=rot if len(stack)==1 else basis[parent]@rot
            col+=3
    assert raw.shape[1]==col and not stack
    pelvis=(joints['LeftUpLeg']+joints['RightUpLeg'])/2
    chest=(joints['LeftArm']+joints['RightArm'])/2
    parts=[pelvis, joints['Neck1'], joints['Head']]
    for side in ('Left','Right'):
        parts.extend(joints[side+x] for x in ('UpLeg','Leg','Foot','ToeBase','Arm','ForeArm','Hand'))
    parts.append(chest)
    p=np.stack(parts,axis=1)[:,:,[2,0,1]]*(.0254/.45)
    foot=p[:,[5,6,12,13],2].reshape(len(p),2,2)
    floor=np.quantile(foot,.05,axis=0)
    heights=np.maximum(0.,(foot-floor).min(2))
    assert np.isfinite(p).all() and p.shape[1:]==(18,3)
    return p,heights,floor,count

def main():
    out.mkdir(parents=True,exist_ok=True)
    get('READMEFIRST.txt')
    index=get('cmu-mocap-index-text.txt').decode('latin1').splitlines()
    meta={}
    for i,(trial,title) in enumerate(selections,1):
        rel='data/'+trial.split('_')[0].zfill(3)+'/'+trial+'.bvh'
        body=get(rel)
        p,h,floor,count=parse(body)
        key=f'C{i:02}'
        dest=out/(key+'.npz')
        np.savez(dest,p=p,heights=h,source_indices=np.arange(1,count,4))
        meta[key]=dict(name=title,source=trial,url=base+rel,sha256=sha256(body).hexdigest(),
             subject=trial.split('_')[0],description=next(t.split(None,1)[1] for t in index if t.startswith(trial)),
             coordinate='m, +X forward +Y left +Z up, BVH (Z,X,Y) * .0254/.45',
             raw_frames=count,raw_fps=120,first_frame=1,stride=4,frames=len(p),fps=30,
             heights='min of ankle/toe vertical offsets from respective trial 5th percentiles, clipped at zero',
             floor_m=floor.tolist(),license='CMU Graphics Lab motion capture database; no direct data resale. BVH conversion by Bruce Hahne, no added restrictions. See READMEFIRST.txt.',
             origin='https://mocap.cs.cmu.edu/',credit='CMU Graphics Lab Motion Capture Database, funded by NSF EIA-0196217.',
             file_hash=sha256(dest.read_bytes()).hexdigest())
        print(key,trial,len(p),np.round([p[:,0,2].min(),p[:,0,2].max(),*h.max(0),np.quantile(h.min(1),.95)],3),flush=True)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__':main()
