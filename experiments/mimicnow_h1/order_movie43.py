"""Prepare the E05 diagnostic and verify the saved poses and traces of both tests."""
from pathlib import Path
import json,shutil,subprocess,sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from src.motion_library import digest,geometry
from src.spec import convert
from src.robot import load
from src.kinematics import Kinematics
from u41_report import verify_movie
from night import find_ffmpeg

repo=Path(__file__).resolve().parents[2]
root=repo/'output/mimicnow_h1'
order=root/'U43order'
repeat=root/'U43repeat'
ev=root/'U43eval'
movie=root/'U43orderMovie'
video=repo/'media/recordings/Anon_H1_U43_order.mp4'
def read(f):
    return json.loads(f.read_text(encoding='utf8'))
def save(f,data):
    f.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')
def trace(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def fkposes(t):
    a=t['s1'][:,0].double().numpy()
    rot=Rotation.from_quat(a[:,[4,5,6,3]]).as_matrix().reshape(len(a),9)
    x=np.column_stack([a[:,:3],rot,a[:,7:]])
    fk=Kinematics(load())
    names=fk.names
    sole=geometry(x)[2]
    y=torch.tensor(x)
    pos,r,_,_=fk(y[:,:3],y[:,3:12].reshape(-1,3,3),y[:,12:15],y[:,15:18],y[:,18:49],y[:,49:])
    xyz=convert(pos,inverse=True).numpy()
    rot=convert(r,'rotation',True).numpy()
    q=Rotation.from_matrix(rot.reshape(-1,3,3)).as_quat().reshape(*pos.shape[:2],4)
    err=float(np.linalg.norm(sole-t['sole'][:,0].numpy(),axis=-1).max())
    return np.concatenate([xyz,q],axis=-1),names,err


def crosscheck(folder,key):
    poses,names,gap=fkposes(trace(folder/(key+'.pt')))
    with np.load(folder/(key+'.npz')) as z:
        actual=z['poses'][:,[z['names'].tolist().index(k) for k in names]]
    dist=np.linalg.norm(poses[:,:,:3]-actual[:,:,:3],axis=-1)
    q=poses[:,:,3:]
    b=actual[:,:,3:]
    diff=np.minimum(np.linalg.norm(q-b,axis=-1),np.linalg.norm(q+b,axis=-1))
    return dict(corners_m=gap,xyz_m=float(dist.max()),quaternion=float(diff.max()))

 

def prepare():
    o=read(order/'result.json')
    a=read(repeat/'result.json')
    assert a['plan']['actor']==o['sha256']==digest(Path(o['checkpoint']))
    assert a['plan']['initial']['current']==o['official']==digest(ev/'result.json')
    assert digest(ev/'E05.npz')==o['left']
    assert all(digest(repeat/r['trace'])==r['sha256'] for r in a['rows'])
    checks={key:crosscheck(order,key) for key in o['metrics']}
    checks['E05']=crosscheck(ev,'E05')
    assert max(max(row.values()) for row in checks.values())<1.e-5
    old=read(ev/'result.json')['metrics']['E05']
    orig=trace(ev/'E05.pt')
    x=np.load(root/'U43dev/E05.npz')['x']
    assert digest(root/'U43dev/E05.npz')==old['ref_hash']
    movie.mkdir(exist_ok=False)
    n=0
    extra={}
    for i,row in enumerate(a['rows']):
        if row['key']!='E05':
            continue
        assert row['actor']=='U43' and row['ref_sha256']==old['ref_hash'] and a['rows'][i-1]['key']=='D01'
        n+=1
        label=f'E05-F{n}'
        src=repeat/row['trace']
        t=trace(src)
        pose,names,error=fkposes(t)
        assert error<1.e-5
        shutil.copyfile(src,movie/(label+'.pt'))
        np.savez(movie/(label+'.npz'),poses=pose,names=names)
        extra[label]=dict(label=label,name='D01 后 · 关节状态回放',trace=row['sha256'],source=row['trace'],
                          lead='D01',clear=False,ref_hash=row['ref_sha256'],poses=digest(movie/(label+'.npz')),
                          video=video.name,planned=old['planned'],active_steps=old['active_steps'],
                          steps=row['steps'],passed=row['passed'],terminated=row['terminated'],
                          first_N=row['first_substep_N'],corner_error_m=error)
    assert len(extra)==4
    for k,m in o['metrics'].items():
        for suffix,field in [('.npz','poses'),('.pt','trace')]:
            src=order/(k+suffix)
            assert digest(src)==m[field]
            shutil.copyfile(src,movie/src.name)
    entries={'E05-00':o['metrics']['E05-00'],**extra,**o['metrics']}
    start=0
    for k,m in entries.items():
        m['video_start']=start
        start+=m['planned']
        t=trace(movie/(k+'.pt'))
        assert torch.equal(t['s'][0],orig['s'][0])
        assert torch.allclose(t['target'][0],orig['target'][0],rtol=0.,atol=1.e-6)
        s=t['s1'][:,0].numpy()
        assert len(s)==m['steps'] and bool(t['term'].any())==m['terminated']
        xy=np.linalg.norm(s[:,:2]-x[1:len(s)+1,:2],axis=1)
        q=np.rad2deg(abs(s[:,13:44]-x[1:len(s)+1,18:49]))
        good=not m['terminated'] and len(s)==len(x)-1 and q.mean()<=10 and xy.mean()<=.15 and np.quantile(xy,.95)<=.3 and xy[-1]<=.05 and np.linalg.norm(s[-60:,7:9],axis=1).mean()<=.05
        assert bool(good)==m['passed']
        m['peak_xy_m']=float(xy.max())
        m['state_delta_m']=float((orig['s1'][:len(s),0,:2]-t['s1'][:,0,:2]).norm(dim=-1).max())
    save(movie/'result.json',dict(**{**o,'metrics':entries,'frames':start},fk_check=checks,
                                 original_order=digest(order/'result.json'),previous_check=digest(repeat/'result.json')))
    print('PASS',len(entries),'trials',start,'frames',max(max(v.values()) for v in checks.values()))


def verify():
    data=read(movie/'result.json')
    entries=list(data['metrics'].values())
    assert len(entries)==17 and digest(Path(data['checkpoint']))==data['sha256']
    assert data['official']==digest(ev/'result.json') and data['left']==digest(ev/'E05.npz')
    assert data['original_order']==digest(order/'result.json') and data['previous_check']==digest(repeat/'result.json')
    timeline=movie/(video.stem+'_timeline.json')
    assert read(timeline)==entries
    samples=[]
    for m in entries:
        assert digest(movie/(m['label']+'.pt'))==m['trace']
        assert digest(movie/(m['label']+'.npz'))==m['poses']
        samples.extend([m['video_start']+i for i in (14,min(m['steps']-1,m['active_steps']-1),m['planned']-1)])
    sheets=verify_movie(video,data['frames'],samples,movie,'order')
    # All 17 left panels must show exactly the same recorded pose sequence.
    # Compare decoded images as well as the source data and timeline. Ignore
    # text, the divider, and the occasional hand near the far edge.
    decoded=subprocess.run([find_ffmpeg(),'-v','error','-xerror','-i',str(video),
             '-vf','crop=512:600:64:56,scale=128:150','-pix_fmt','rgb24','-f','rawvideo','-'],
             capture_output=True,check=True).stdout
    views=np.frombuffer(decoded,dtype=np.uint8).reshape(len(entries),151,150,128,3)
    ref=views[0].astype(np.int16)
    differences=[float(np.abs(seq-ref).mean()) for seq in views]
    print('left view MAE / 255',differences)
    assert max(differences)<1.5
    save(movie/'verified.json',dict(sha256=digest(video),video=str(video),checkpoint=data['sha256'],
                 timeline=digest(timeline),scores=digest(movie/'result.json'),frames=data['frames'],sheets=sheets,
                 left_rgb_mae=differences,renderer=digest(Path(__file__).with_name('record_720p.py'))))
    print('PASS',video,data['frames'],sheets)


if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1:]==['verify']:
        verify()
    else:
        assert len(sys.argv)==1
        prepare()
