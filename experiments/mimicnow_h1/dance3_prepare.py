"""Local source Anon dance to symmetric H1, without reading policy outputs."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from src.kinematics import Kinematics
from src.robot import load
from src.motion_library import geometry,digest
from src.spec import convert
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from source.train_workflow.utils.retarget.upper_body_ik import SourceSkeleton
from pxr import UsdGeom,UsdSkel
torch.set_num_threads(2)
out=root/'output/mimicnow_h1'/sys.argv[1]
out.mkdir(exist_ok=False)
data=load()
fk=Kinematics(data)
bank={}
def ten(a):return torch.tensor(a,dtype=torch.double)
def prepare(key,name,title):
    path=root/'output/dance_batch_fixed_ik_20261117'/name/'source.usdc'
    sk=SourceSkeleton(path)
    assert sk.fps==30 and sk.first==0
    names=['下半身',sk.chest,'頭']+[p+n for p in '左右' for n in ('ひざ','足首','腕','ひじ','手首')]
    ids=[sk.names[n] for n in names]
    raw=np.stack([sk.frame(t/30)[ids] for t in range(451)])
    C=sk.to_robot
    P=raw[:,:,:3,3]@C.T
    R=C@raw[:,:,:3,:3]@sk.rest[ids,:3,:3].transpose(0,2,1)@C.T
    v=np.linalg.norm(np.gradient(P,axis=0)*30,axis=-1)
    def cost(t):
        foot=P[t,[4,9]]
        return (abs(foot[:,2]-.087).sum()*15+v[t,[0,4,9]].sum()+
            np.linalg.norm(P[t,0,:2]-foot[:,:2].mean(0))*3+abs(P[t,0,2]-.92)*3)
    i=min(range(30,331),key=lambda t:cost(t)+.4*cost(t+120))
    span=slice(i,i+121)
    yaw=np.arctan2(R[i,0,1,0],R[i,0,0,0])
    A=Rotation.from_rotvec([0,0,-yaw]).as_matrix()
    P=(P[span]-P[i,0]*[1,1,0])@A.T
    R=A@R[span]
    mesh=UsdGeom.Mesh.Get(sk.stage,'/Character/Body')
    b=UsdSkel.BindingAPI(mesh)
    pts=np.asarray(mesh.GetPointsAttr().Get())
    joints=np.asarray(b.GetJointIndicesPrimvar().Get()).reshape(-1,4)
    weights=np.asarray(b.GetJointWeightsPrimvar().Get()).reshape(-1,4)
    shoes=[]
    for j,p in enumerate('左右'):
        leg=[n for k,n in sk.names.items() if k.startswith(p) and ('足' in k or 'ひざ' in k)]
        mask=(pts[:,0]*(1-2*j)>0)&(pts[:,2]<sk.rest[sk.names[p+'足首'],2,3]+.005)&((np.isin(joints,leg)*weights).sum(1)>=.99)
        ix=np.flatnonzero(mask)
        assert len(ix)==200,len(ix)
        shoes.append(ix)
    ix=np.concatenate(shoes)
    hp=np.c_[pts[ix],np.ones(len(ix))]
    heights=[]
    for t in range(i,i+121):
        T=np.asarray(sk.query.ComputeSkinningTransforms(t))
        z=(np.einsum('vi,vwi->vw',hp,T[joints[ix],:,2])*weights[ix]).sum(1)
        heights.append((z-pts[ix,2].min()).reshape(2,-1).min(1))
    heights=np.maximum(np.array(heights)-.003,0)
    a=P[:,0].copy()
    a[:,2]=np.maximum(a[:,2],.60)
    base=ten(a)
    r=ten(R[:,0])
    link=[fk.names.index(n) for n in ['waist_pitch','neck_pitch']+[s+'_'+k for s in ('left','right') for k in ('knee_pitch','ankle_roll','shoulder_yaw','elbow_flex','wrist_deviation')]]
    limits=ten([j['limits'] for j in data['joints']])
    target=ten(P[:,1:]-P[:,:1])
    q=torch.zeros((121,31),dtype=torch.double)
    q[:,[14,27]]=ten([-.65,.65])
    q[:,[8,21]]=.35
    q.requires_grad_()
    opt=torch.optim.LBFGS([q],max_iter=135,line_search_fn='strong_wolfe',history_size=15)
    targetR=ten(R[:,[1,2,4,9,7,12]])
    points=ten([[-.060743,y,-.0870503] for y in [-.035,.035]]+[[.169257,y,-.0870503] for y in [-.035,.035]])
    second=False
    def closure():
        opt.zero_grad()
        pos,rot,*_=fk(base,r,base,base,q,q)
        delta=pos[:,link]-base[:,None]-target
        err=(delta.square().sum(-1)*ten([0,0,2,12,1,2,4,2,12,1,2,4])).sum()
        err+=((rot[:,[link[k] for k in (0,1,3,8,6,11)]]-targetR).square().sum((-1,-2))*ten([.035,.015,.025,.025,.002,.002])).sum()
        err+=20*(q-q.clamp(limits[:,0],limits[:,1])).square().sum()+.00015*q.square().sum()
        err+=.002*q.diff(dim=0).square().sum()+.025*q.diff(n=2,dim=0).square().sum()
        if second:
            feet=[link[3],link[8]]
            h=pos[:,feet,2]+(rot[:,feet,2]@points.T).amin(-1)
            shift=ten(heights)-h
            err+=60*shift.diff(dim=1).square().sum()+2*shift.square().sum()+40*shift.diff(n=2,dim=0).square().sum()
        err.backward()
        return err
    opt.step(closure)
    second=True
    torch.optim.LBFGS([q],max_iter=100,line_search_fn='strong_wolfe',history_size=15).step(closure)
    q=q.detach().clamp(limits[:,0],limits[:,1]).numpy()
    speed=np.array([j['velocity'] for j in data['joints']])
    q=gaussian_filter1d(q,.65,axis=0)
    for seq in (q,q[::-1]):
        for j in range(1,len(q)):seq[j]=seq[j-1]+np.clip(seq[j]-seq[j-1],-speed/30,speed/30)
    x=np.zeros((181,80),dtype=np.float32)
    x[:121,:3]=a
    x[:121,3:12]=r.reshape(-1,9).numpy()
    x[:121,18:49]=q
    x[121:]=x[120]
    def sole():return geometry(x[:121])[2][...,2].min(-1)
    dz=heights.min(1)-sole().min(1)
    x[:121,2]+=dz
    x[121:]=x[120]
    x[:120,12:15]=np.gradient(x[:121,:3],axis=0)[:120]*30
    x[:120,15:18]=Rotation.from_matrix(R[1:,0]@R[:-1,0].transpose(0,2,1)).as_rotvec()*30
    x[:120,49:]=np.gradient(q,axis=0)[:120]*30
    p,o,*_=fk(*[ten(u) for u in (x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:15],x[:,15:18],x[:,18:49],x[:,49:])])
    xyz=convert(p,inverse=True).numpy()
    quat=Rotation.from_matrix(convert(o,'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*xyz.shape[:2],4)
    f=out/(key+'.npz')
    np.savez(f,x=x,poses=np.concatenate((xyz,quat),-1),names=fk.names,source_heights=heights)
    assert np.isfinite(x).all()
    info=dict(name=title,source=str(path),sha=digest(path),start=i,end=i+120,hash=digest(f),
        min_z=float(x[:,2].min()),swing_frames=int((heights.max(1)>.025).sum()),
        sole_rms_cm=float(np.sqrt(np.mean((sole()-heights)**2))*100),max_z_shift_cm=float(abs(dz).max()*100),
        wrist_rms_cm=float(np.sqrt(np.mean(np.sum(((p[:121,[link[6],link[11]]]-p[:121,:1]).numpy()-(P[:,[7,12]]-P[:,:1]))**2,-1)))*100))
    bank[key]=info
    print(key,info,flush=True)
for k,n,t in [('D01','ni_zui_zhong_yao','你最重要'),('D02','ji_le_jing_tu','极乐净土'),('D03','deepbluetown','Deep Blue Town'),('D04','IRIS_OUT','IRIS OUT')]:
    prepare(k,n,t)
(out/'manifest.json').write_text(json.dumps(bank,ensure_ascii=False,indent=2),encoding='utf8')
