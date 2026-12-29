"""U4.0 marker retargeting. No policy, checkpoint or performance data are inputs."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as filt, label
from scipy.spatial.transform import Rotation
import torch
from .kinematics import Kinematics
from .robot import load
from .motion_library import geometry,validate
from .spec import convert

rig=load()
fk=Kinematics(rig)
sides=('left','right')
def links(name):return [fk.names.index(s+'_'+name) for s in sides]
feet=links('ankle_roll')
joints=rig['joints']
limits=np.array([j['limits'] for j in joints])
speeds=np.array([j['velocity'] for j in joints])
col=rig['bodies']['left_ankle_roll']['colliders'][0]
corners=np.array([[col['points_h1'][k][0],y,col['points_h1'][k][2]] for k in ['heel','toe'] for y in [-.0475,.0475]])
def tensor(a):return torch.as_tensor(a,dtype=torch.float64)
def norm(a):return np.linalg.norm(a,axis=-1)
def unit(a):return a/np.maximum(norm(a)[...,None],1e-6)
def zrot(a):return Rotation.from_rotvec(a[...,None]*np.array([0.,0.,1.])).as_matrix()
def smooth(a,s=1.):return filt(a,s,axis=0,mode='nearest')
def runs(mask):
    ids,n=label(mask)
    for i in range(1,n+1):yield np.flatnonzero(ids==i)

def penalty(pos,rot,pairs):
    C=np.asarray(rig['usd_to_h1'])
    result=pos.new_zeros(())
    for pair in pairs:
        a,b=pair.split('/')
        i,j=fk.names.index(a),fk.names.index(b)
        u,v=[rig['bodies'][k]['colliders'][0] for k in (a,b)]
        if u['kind']=='Cube':
            i,j,u,v=j,i,v,u
        if u['kind']!='Capsule':continue
        def segment(k,c):
            M=C@np.array(c['usd_local_matrix'])[:3]
            d=M[:,2]*c['height']/2
            center=pos[:,k]+rot[:,k]@tensor(M[:,3])
            axis=rot[:,k]@tensor(d)
            return center,axis
        a0,d=segment(i,u)
        grid=torch.linspace(-1.,1.,17,dtype=d.dtype)
        samples=a0[:,None]+d[:,None]*grid[None,:,None]
        if v['kind']=='Capsule':
            b0,e=segment(j,v)
            rel=samples-b0[:,None]
            t=((rel*e[:,None]).sum(-1)/e.square().sum(-1)[:,None].clamp_min(1e-10)).clamp(-1,1)
            gap=(rel-t[:,:,None]*e[:,None]).norm(dim=-1)-v['radius']
        else:
            rel=(samples-pos[:,j,None])@rot[:,j]@tensor(C)
            dist=(rel-tensor(np.array(v['usd_local_matrix'])[:3,3])).abs()-tensor(v['dims_usd'])*.5
            gap=dist.relu().norm(dim=-1)+dist.amax(-1).clamp_max(0)
        result=result+(u['radius']+.008-gap.amin(1)).relu().square().sum()
    return result

def select(p,h):
    # One contiguous native-speed window. Prefer quiet boundaries, favour non-idle middle.
    count=min(120,len(p)-1)
    if count<30: raise ValueError('Need at least one second')
    v=norm(np.gradient(smooth(p,1.3),axis=0))*30
    cost=2*h.max(1).clip(0,.25)+.4*v[:,0]+.18*v[:,[5,12]].mean(1)+.03*v[:,[9,16]].mean(1)
    move=(v[:,[5,12,9,16]].clip(0,2).mean(1))
    amount=np.convolve(move,np.ones(count+1)/(count+1),'valid')
    start=int((cost[:-count]+.7*cost[count:]-.85*amount).argmin())
    return start,count

def fit(p,h):
    p=smooth(p,1.2)
    n=len(p)
    # Keep the source translation in units of the target leg length.
    lengths=norm(p[:,[3,10]]-p[:,[4,11]])+norm(p[:,[4,11]]-p[:,[5,12]])
    scale=.794/np.median(lengths)
    if not .55<scale<1.6:raise ValueError(scale)
    original_h=h*scale
    lateral=p[:,3]-p[:,10]
    yaw=smooth(np.unwrap(np.arctan2(-lateral[:,0],lateral[:,1])),1)
    p=(p-p[0,0]*[1,1,0])@zrot(yaw[0])*scale
    yaw-=yaw[0]
    R=zrot(yaw)
    p0=p[:,0].copy()
    h=smooth(np.maximum(h*scale-.008,0),.65)
    # Estimate ground from the lower foot. Do not flatten true flight.
    point=p[:,[5,12]].copy()
    p0[:,2]+= .0494+.08705-(point[:,:,2]-h).min(1)
    p0[:,2]=smooth(p0[:,2],1.3)
    front=p[:,[6,13]]-point
    heading=np.unwrap(np.arctan2(front[:,:,1],front[:,:,0]),axis=0)
    heading=yaw[:,None]+np.clip(np.angle(np.exp(1j*(heading-yaw[:,None]))),-.73,.73)
    heading=smooth(heading,1.3)
    # Lock stationary footprints, keeping genuine pivots and toe-off.
    xy=point[:,:,:2].copy()
    for j in range(2):
        speed=norm(np.gradient(xy[:,j],axis=0))*30
        # No jumps in these 30 takes. Keep the planted foot down; a fast
        # travelling foot needs clearance even with a noisy toe marker.
        h[:,j]=np.maximum(h[:,j],smooth(np.clip((speed-.28)*.09,0,.035),.8))
        for run in runs((h[:,j]<.018)&(speed<.42)):
            if len(run)<3:continue
            xy[run,j]=np.median(xy[run,j],axis=0)
            if np.ptp(heading[run,j])<.22:heading[run,j]=np.median(heading[run,j])
            h[run,j]=0
    xy=smooth(xy,.9)
    h-=np.minimum(h.min(1,keepdims=True),.018)
    h=smooth(h,1.)
    # Slight stance widening if a source has narrow hips or crosses its feet.
    lat=R[:,:,1]
    width=np.einsum('ij,ij->i',xy[:,0]-xy[:,1],lat[:,:2])
    adj=np.clip(.132-width,0,.12)*.5
    xy+=smooth(adj[:,None,None]*np.array([1,-1])[None,:,None]*lat[:,None,:2],1.5)
    footR=zrot(heading.ravel()).reshape(n,2,3,3)
    loc=np.concatenate((xy,h[:,:,None]+.08705),axis=2)
    chest_y=unit(p[:,7]-p[:,14])
    chest_up=unit(p[:,1]-p[:,0])
    chest_x=unit(np.cross(chest_y,chest_up))
    chest=np.stack([chest_x,chest_y,np.cross(chest_x,chest_y)],axis=-1)
    arm=unit(p[:,[8,15]]-p[:,[7,14]])*.215
    hand=unit(p[:,[9,16]]-p[:,[8,15]])*.205
    neck=unit(p[:,2]-p[:,1])
    knee=unit(p[:,[4,11]]-p[:,[3,10]])*.38
    q=torch.zeros(n,31,dtype=torch.float64)
    q[:,[12,25]]=.46
    q[:,[14,27]]=tensor([-.65,.65])
    q[:,[8,21]]=.35
    q[:,[7,20]]=-.16
    q[:,[9,22]]=-.19
    q.requires_grad_()
    base=tensor(p0).clone().requires_grad_()
    r=tensor(R)
    lo,hi=tensor(limits.T)
    fR=tensor(footR)
    target=tensor(loc)
    ci=fk.names.index('waist_pitch')
    ni=fk.names.index('neck_pitch')
    s,e,w=links('shoulder_yaw'),links('elbow_flex'),links('wrist_deviation')
    hip,k=links('hip_pitch'),links('knee_pitch')
    floor=tensor(corners)
    active=set()
    def loss():
        opt.zero_grad()
        pos,rot,*_=fk(base,r,base,base,q,q)
        d=base-tensor(p0)
        ankle=pos[:,feet]
        orient=rot[:,feet]
        z=ankle[:,:,2]+(orient[:,:,2]@floor.T).amin(-1)
        wrist=pos[:,w]-pos[:,s]
        elbow=pos[:,e]-pos[:,s]
        delta=ankle-target
        err=3*d.square().sum()+6*delta.square().sum()+.052*(orient-fR).square().sum()
        err+=.6*(pos[:,k]-pos[:,hip]-tensor(knee)).square().sum()
        err+=.10*(rot[:,ci]-tensor(chest)).square().sum()+.04*(rot[:,ni,:,2]-tensor(neck)).square().sum()
        err+=2*(elbow-tensor(arm)).square().sum()+4*(wrist-tensor(arm+hand)).square().sum()
        err+=.0003*q.square().sum()+.003*q.diff(dim=0).square().sum()+.02*q.diff(n=2,dim=0).square().sum()
        err+=20*(q-q.clamp(lo,hi)).square().sum()+5*d.diff(n=2,dim=0).square().sum()
        if tighten:
            err+=60*(z-tensor(h)).square().sum()+.2*(orient-fR).square().sum()
            err+=12*delta.diff(dim=0).square().sum()+.3*orient.diff(dim=0).square().sum()
            # Separate the bounding footprints along the lateral direction.
            ext=(orient[:,:,:2,:]@floor.T).transpose(2,3)+ankle[:,:,None,:2]
            proj=(ext*tensor(lat[:,None,None,:2])).sum(-1)
            err+=10*(.004+proj[:,1].amax(1)-proj[:,0].amin(1)).relu().square().sum()
            if active:err+=100*penalty(pos,rot,active)
        err.backward()
        return err
    for tighten,iters in [(False,90),(True,105)]:
        opt=torch.optim.LBFGS([q,base],max_iter=iters,history_size=14,line_search_fn='strong_wolfe')
        opt.step(loss)
    from .u4_check import collisions
    initial={}
    for attempt in range(3):
        with torch.no_grad():
            P,O,*_=fk(base,r,base,base,q.clamp(lo,hi),q)
            _,hits,_=collisions(P.numpy(),O.numpy())
        if not attempt:initial=hits
        if not hits:break
        active.update(hits)
        opt=torch.optim.LBFGS([q,base],max_iter=100,history_size=16,line_search_fn='strong_wolfe')
        opt.step(loss)
    ang=smooth(np.clip(q.detach().numpy(),*limits.T),1.15)
    for seq in (ang,ang[::-1]):
        for t in range(1,n):
            seq[t]=seq[t-1]+np.clip(seq[t]-seq[t-1],-speeds/30,speeds/30)
    # Filtering can push a hand through a thigh, even if the unfiltered poses
    # were collision-free. Re-check the actual samples and repair in joint space.
    anchor=tensor(ang.copy())
    adjust=anchor.clone().requires_grad_()
    fixed=base.detach()
    def repair():
        opt.zero_grad()
        pos,rot,*_=fk(fixed,r,fixed,fixed,adjust,adjust)
        change=adjust-anchor
        err=change.square().sum()+2*change.diff(dim=0).square().sum()+10*change.diff(n=2,dim=0).square().sum()
        err+=300*(adjust-adjust.clamp(lo,hi)).square().sum()
        err+=500*(adjust.diff(dim=0).abs()-tensor(speeds)/30*.995).relu().square().sum()
        err+=3000*penalty(pos,rot,active)
        orient=rot[:,feet]
        ext=(orient[:,:,:2,:]@floor.T).transpose(2,3)+pos[:,feet,None,:2]
        proj=(ext*tensor(lat[:,None,None,:2])).sum(-1)
        err+=500*(.004+proj[:,1].amax(1)-proj[:,0].amin(1)).relu().square().sum()
        err+=400*((pos[:,feet,2]+(orient[:,:,2]@floor.T).amin(-1))-zref).square().sum()
        err.backward()
        return err
    for attempt in range(4):
        with torch.no_grad():
            P,O,*_=fk(fixed,r,fixed,fixed,adjust,adjust)
            if not attempt:zref=P[:,feet,2]+(O[:,feet,2]@floor.T).amin(-1)
            _,hits,_=collisions(P.numpy(),O.numpy())
        if not hits:break
        active.update(hits)
        opt=torch.optim.LBFGS([adjust],max_iter=75,history_size=18,line_search_fn='strong_wolfe')
        opt.step(repair)
        with torch.no_grad():
            adjust.clamp_(lo,hi)
            ang=adjust.detach().numpy()
            for seq in (ang,ang[::-1]):
                for t in range(1,n):seq[t]=seq[t-1]+np.clip(seq[t]-seq[t-1],-speeds/30,speeds/30)
    x=np.zeros((n+60,80),np.float32)
    x[:n,:3]=smooth(base.detach().numpy(),1.15)
    x[:n,3:12]=R.reshape(n,9)
    x[:n,18:49]=ang
    soles=geometry(x[:n])[2]
    x[:n,2]+=h.min(1)-soles[...,2].min((1,2))
    x[:n-1,12:15]=np.gradient(x[:n,:3],axis=0)[:-1]*30
    x[:n-1,17]=np.gradient(yaw)[:-1]*30
    x[:n-1,49:]=np.gradient(ang,axis=0)[:-1]*30
    x[n:]=x[n-1]
    contact,qa=validate(x)
    assert qa['sole_min_m']>=-1e-5
    P,O,*_=fk(*[tensor(u) for u in (x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:15],x[:,15:18],x[:,18:49],x[:,49:])])
    xyz=convert(P,inverse=True).numpy()
    quat=Rotation.from_matrix(convert(O,'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*xyz.shape[:2],4)
    wrist=P[:n,w].numpy()-P[:n,s].numpy()
    qa.update(scale=float(scale),initial_hits=initial,wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist-arm-hand)**2))*100),
              speed_ratio=qa['velocity_fraction'],root_shift_cm=float(norm(x[:n,:3]-p0).max()*100))
    return dict(x=x,bones=P.numpy(),poses=np.concatenate([xyz,quat],axis=-1),names=fk.names,contact=contact,heights=original_h,adjusted_heights=h),qa
