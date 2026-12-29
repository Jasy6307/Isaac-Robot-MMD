"""Decode selected 100STYLE BVHs. Source axes +Z forward, +X left, +Y up; cm -> m."""
import csv,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import resample_poly
from style4_fetch import CHOICE, HERE, CREDIT, URL

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def decode(path,begin,end):
    header,motion=path.read_text(encoding='ascii').split('MOTION')
    offsets={}
    parents={}
    stack=[]
    names=[]
    for line in header.splitlines():
        f=line.strip().split()
        if not f:continue
        if f[0] in ('ROOT','JOINT'):
            name=f[1]
            parents[name]=stack[-1] if stack else None
            names.append(name)
        elif f[0]=='End':
            name=stack[-1]+'End'
            parents[name]=stack[-1]
        elif f[0]=='{':
            stack.append(name)
        elif f[0]=='}':
            stack.pop()
        elif f[0]=='OFFSET':
            offsets[stack[-1]]=np.array(f[1:],float)
        elif f[0]=='CHANNELS':
            assert f[-3:]==['Yrotation','Xrotation','Zrotation']
            if stack[-1]=='Hips':assert f[2:5]==['Xposition','Yposition','Zposition']
            else:assert f[1]=='3'
    nline,dtline,raw=motion.strip().split('\n',2)
    n=int(nline.split(':')[-1])
    assert 0<=begin<end<=n and abs(float(dtline.split(':')[-1])-1/60)<1.e-6
    x=np.fromstring(raw,sep=' ').reshape(n,3+3*len(names))[begin:end]
    local=Rotation.from_euler('YXZ',x[:,3:].reshape(-1,3),degrees=True).as_matrix().reshape(len(x),len(names),3,3)
    pos={}
    rot={}
    for j,name in enumerate(names):
        parent=parents[name]
        if parent is None:
            pos[name]=x[:,:3]+offsets[name]
            rot[name]=local[:,j]
        else:
            pos[name]=pos[parent]+rot[parent]@offsets[name]
            rot[name]=rot[parent]@local[:,j]
    hip=(pos['LeftHip']+pos['RightHip'])/2
    chest=(pos['LeftShoulder']+pos['RightShoulder'])/2
    head=pos['Head']+rot['Head']@(offsets['HeadEnd']*.5)
    points=[hip,pos['Neck'],head]+[pos[s+b] for s in ('Left','Right') for b in ('Hip','Knee','Ankle','Toe','Shoulder','Elbow','Wrist')]+[chest]
    p=np.stack(points,axis=1)[:,:,[2,0,1]]*.01
    p=resample_poly(p,1,2,axis=0,padtype='line')
    assert np.isfinite(p).all() and len(p)>=121
    z=p[:,[5,6,12,13],2].reshape(-1,2,2)
    ground=np.percentile(z,3,axis=0)
    h=np.maximum((z-ground).min(axis=-1),0)
    return p,h,n,ground

def main():
    raw=HERE/'raw'
    trim=raw/'Frame_Cuts.csv'
    with trim.open(encoding='utf-8-sig') as f:
        cuts={r['STYLE_NAME']:r for r in csv.DictReader(f)}
    manifest={}
    for i,(base,title) in enumerate(CHOICE,1):
        key=f'S{i:02d}'
        file=raw/(base+'.bvh')
        style,tag=base.rsplit('_',1)
        begin,end=[int(cuts[style][tag+t]) for t in ('_START','_STOP')]
        p,h,n,g=decode(file,begin,end)
        dest=HERE/(key+'.npz')
        np.savez_compressed(dest,p=p,heights=h)
        manifest[key]=dict(name=title,source=file.name,url=URL,member=f'100STYLE/{style}/{file.name}',
                           sha256=sha(file),download_dir='raw',dataset='100STYLE',attribution=CREDIT,
                           license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',
                           homepage='https://www.ianxmason.com/100style/',doi='10.1145/3522618',
                           source_fps=60,source_frames=n,start=begin,stop_exclusive=end,step=2,fps=30,
                           frames=len(p),cut_file_sha256=sha(trim),normalized_sha256=sha(dest),
                           changes='Trimmed per author frame cuts [start, stop). BVH FK, cm to metres, axes ZXY, anti-alias and decimate to 30 Hz. Output i maps to source frame start + 2*i.',
                           ankle_toe_baseline_m=g.tolist(),height_method='min of ankle and toe Z above respective third-percentile offsets, lower-clamped at zero.')
        print(key,base,len(p),np.round(g.ravel(),3),np.round(np.percentile(h,[50,95,100]),3),flush=True)
    (HERE/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':main()
