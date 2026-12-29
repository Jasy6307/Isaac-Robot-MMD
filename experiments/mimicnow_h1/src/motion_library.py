"""Versioned 30 Hz H1 library. Frame 0 is the reset pose. No implicit padding."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .spec import BASE, LAYOUT
from .kinematics import Kinematics
from .robot import load
from .mobility import generate, HZ, NAMES

RIG = BASE/'configs/anon_v4.json'
ASSET = BASE/'configs/anon_h1_symmetric.usda'
SCHEMA = 'anon-h1-motion-v1'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometry(x):
    data = load()
    fk = Kinematics(data)
    s = torch.tensor(x,dtype=torch.float64)
    p,r,_,_ = fk(s[:,:3],s[:,3:12].reshape(-1,3,3),s[:,12:15],s[:,15:18],s[:,18:49],s[:,49:])
    ids = [fk.names.index(j+'_ankle_roll') for j in ('left','right')]
    pos,rot = p[:,ids].numpy(), r[:,ids].numpy()
    col = data['bodies']['left_ankle_roll']['colliders'][0]
    pts = col['points_h1']
    half = col['dims_usd'][0]/2
    corners = np.array([[pts[tag][0],y,pts[tag][2]] for tag in ('heel','toe') for y in (-half,half)])
    soles = pos[:,:,None,:] + corners @ rot.transpose(0,1,3,2)
    com = np.array([data['bodies'][j]['com'] for j in fk.names])
    mass = np.array([data['bodies'][j]['mass'] for j in fk.names])
    centers = p.numpy()+(r.numpy()@com[...,None])[...,0]
    return pos,rot,soles,np.average(centers,axis=1,weights=mass)


def validate(x, expected=None):
    if x.ndim!=2 or x.shape[1]!=80 or len(x)<62 or not np.isfinite(x).all():
        raise ValueError('Invalid trajectory')
    if not np.allclose(x[-61:],x[-1],atol=1e-6) or np.abs(x[-60:,49:]).max()>1e-6:
        raise ValueError('Missing final hold')
    rot=x[:,3:12].reshape(-1,3,3)
    if not np.allclose(rot@rot.transpose(0,2,1),np.eye(3),atol=1e-6) or np.linalg.det(rot).min()<.99999:
        raise ValueError('Invalid root rotation')
    js=load()['joints']
    lo,hi=np.array([j['limits'] for j in js]).T
    ratio=float(np.max(np.abs(x[:,49:])/[j['velocity'] for j in js]))
    if (x[:,18:49]<lo-1e-6).any() or (x[:,18:49]>hi+1e-6).any() or ratio>1.00001:
        raise ValueError('Outside joint limits')
    pos,R,sole,com=geometry(x)
    bottom=sole[...,2].min(-1)
    contact=bottom<=.002
    mask=contact[1:]&contact[:-1]
    speed=np.linalg.norm(np.diff(sole[...,:2],axis=0),axis=-1)*HZ
    qa=dict(velocity_fraction=ratio,sole_min_m=float(bottom.min()),max_stance_mps=float(speed[mask].max()),
            peak_lift_m=bottom.max(0).tolist(),max_com_speed=float(np.linalg.norm(np.diff(com,axis=0),axis=1).max()*HZ))
    if expected is not None:
        feet,heads=expected
        yaw=np.arctan2(R[:,:,1,0],R[:,:,0,0])
        # Four separating axes for the horizontal rectangular footprint.
        axes=R[:,:,:2,:2].transpose(0,1,3,2).reshape(-1,4,2)
        proj=sole[...,:2]@axes.transpose(0,2,1)[:,None]
        gap=(proj.min(2)-proj.max(2)[:,::-1]).max((1,2))
        qa.update(ankle_error_m=float(np.abs(pos-feet).max()),heading_error_rad=float(np.abs(yaw-heads).max()),
                  foot_gap_m=float(gap.min()),flat_error=float(np.abs(R[:,:,2,2]-1).max()))
        if (qa['ankle_error_m']>1e-5 or qa['heading_error_rad']>1e-5 or qa['flat_error']>1e-5
                or bottom.min() < -1e-5 or gap.min()<0 or not contact.any(1).all() or qa['max_stance_mps']>.04):
            raise ValueError(qa)
    return contact,qa


def build(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    records,frames,contacts=[],[],[]
    offset=0
    for group,ids in [('L',range(6)),('T',range(1,9)),('M',range(1,9))]:
        for i in ids:
            key=group+str(i)
            expected=None
            events=[]
            if group=='M':
                src=BASE/'src/mobility.py'
                x,feet,heads,events=generate(i)
                expected=(feet,heads)
                name=NAMES[i-1]
                family=['balance','knee','stride','stride','lateral','lateral','stride','turn'][i-1]
            else:
                src=BASE.parents[1]/'output/mimicnow_h1/fusion_v1'/group/f'ref{i}.pt'
                x=torch.load(src,weights_only=True,map_location='cpu').numpy()
                name=key
                family='legacy'
            contact,qa=validate(x,expected)
            print(key,len(x),qa,flush=True)
            records.append(dict(id=key,name=name,offset=offset,frames=len(x),active_steps=len(x)-61,
                role='development' if group=='M' else 'regression',family=family,
                difficulty=('basic','basic','step','step','step','step','sequence','turn')[i-1] if group=='M' else 'legacy',
                source=src.relative_to(BASE.parents[1]).as_posix(),source_sha256=digest(src),
                events=events,quality=qa,sha256=sha256(x.tobytes()).hexdigest()))
            offset+=len(x)
            frames.append(x)
            contacts.append(contact)
    np.save(folder/'states.npy',np.concatenate(frames))
    np.save(folder/'contacts.npy',np.concatenate(contacts))
    manifest=dict(schema=SCHEMA,character='Anon V4 symmetric',rig_sha256=digest(RIG),asset_sha256=digest(ASSET),
        hz=HZ,physics_hz=120,hold_steps=60,reset_index=0,units='m, rad, s; Z up, X forward; root R row-major; world velocities',
        layout=LAYOUT['reference'],contacts='left,right; minimum sole corner Z <= 0.002 m (FK estimate)',
        usage='Local H1 development, procedural trajectories. No external motion source.',clips=records,
        files={n:digest(folder/n) for n in ['states.npy','contacts.npy']})
    (folder/'library.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    lib=MotionLibrary(folder)
    for rec,x,c in zip(records,frames,contacts):
        a,b=lib.get(rec['id'])
        if not np.array_equal(a,x) or not np.array_equal(b,c):
            raise ValueError('Round trip failed')


class MotionLibrary:
    def __init__(self, folder):
        folder=Path(folder)
        m=json.loads((folder/'library.json').read_text(encoding='utf8'))
        if (m['schema']!=SCHEMA or m['rig_sha256']!=digest(RIG) or m['asset_sha256']!=digest(ASSET)
                or m['hz']!=30 or m['physics_hz']!=120 or m['hold_steps']!=60 or m['layout']!=LAYOUT['reference']):
            raise ValueError('Incompatible library')
        for name in ('states.npy','contacts.npy'):
            if digest(folder/name)!=m['files'][name]:
                raise ValueError('Library hash mismatch')
        self.states=np.load(folder/'states.npy',mmap_mode='r')
        self.contacts=np.load(folder/'contacts.npy',mmap_mode='r')
        self.clips={}
        start=0
        for clip in m['clips']:
            if clip['id'] in self.clips or clip['offset']!=start or clip['frames']!=clip['active_steps']+61 or clip['active_steps']<1:
                raise ValueError('Invalid boundaries')
            self.clips[clip['id']]=clip
            start+=clip['frames']
        if (self.states.shape!=(start,80) or self.contacts.shape!=(start,2) or
                self.states.dtype!=np.float32 or self.contacts.dtype!=np.bool_):
            raise ValueError('Invalid storage')

    def get(self,key):
        c=self.clips[key]
        sl=slice(c['offset'],c['offset']+c['frames'])
        return self.states[sl],self.contacts[sl]

    def window(self,key,start,steps):
        x,c=self.get(key)
        if start<0 or steps<=0 or start+steps>=len(x):
            raise IndexError('Window crosses clip boundary')
        return x[start:start+steps+1],c[start:start+steps+1]
