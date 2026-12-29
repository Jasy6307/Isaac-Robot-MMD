"""Convert the target references to link transforms for a clearly marked FK-only movie."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from src.kinematics import Kinematics
from src.robot import load
from src.motion_library import MotionLibrary
from src.spec import convert

def main(d):
    lib=MotionLibrary(d/'library')
    fk=Kinematics(load())
    meta={}
    poses=[]
    off=0
    for i in range(1,9):
        key='M'+str(i)
        x,_=lib.get(key)
        s=torch.tensor(x[1:],dtype=torch.float64)
        pos,rot,*_=fk(s[:,:3],s[:,3:12].reshape(-1,3,3),s[:,12:15],s[:,15:18],s[:,18:49],s[:,49:])
        quat=Rotation.from_matrix(convert(rot,'rotation',True).reshape(-1,3,3).numpy()).as_quat()
        poses.append(np.concatenate((convert(pos,inverse=True).numpy(),quat.reshape(*pos.shape[:2],4)),axis=2))
        meta[key]=dict(start=off,steps=len(s),planned=len(s),label=key,name=lib.clips[key]['name'])
        off+=len(s)
    with (d/'reference.npz').open('xb') as f:
        np.savez(f,poses=np.concatenate(poses),names=fk.names)
    (d/'reference.json').write_text(json.dumps(dict(metrics=meta),ensure_ascii=False,indent=2),encoding='utf8')
    print(off)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    torch.set_num_threads(2)
    main(p.parse_args().run)
