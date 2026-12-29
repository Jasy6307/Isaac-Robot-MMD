"""U4.2. A single feedback policy with short swing and braking preview."""
import numpy as np
import torch
from .u41 import Actor,NA,obs,table
from .motion_library import geometry
from .spec import convert

def brake_mask(x):
    v=np.linalg.norm(x[:,12:14],axis=-1)
    return np.r_[np.zeros(6,bool),v[:-6]-v[6:]>=.20]

def prepare(x):
    """Preserve the U4.1 observation prefix, append only measured-independent goals."""
    f=table(x)
    R=x[:,3:12].reshape(-1,3,3)
    _,_,sole,_=geometry(x)
    z=sole[...,2].min(-1)
    center=sole.mean(2)
    t=np.arange(len(x))
    extra=[]
    for k in (0,2,4,8):
        i=np.minimum(t+k,len(x)-1)
        j=np.minimum(i+1,len(x)-1)
        v=(center[j]-center[i])@R*30.
        dv=((x[i,12:15]-x[:,12:15])[:,None]@R)[:,0,:2]
        extra.extend((np.clip(z[i]*28,0,2),v[:,:,:2].reshape(len(t),4)*.8,dv*2))
    return np.column_stack([f,*extra]).astype('f'),sole.astype('f'),brake_mask(x)

class U42:
    def __init__(self,path,device):
        cp=torch.load(path,map_location='cpu',weights_only=True)
        assert cp['schema']=='u42.1'
        self.actor=Actor(cp['nobs']).to(device)
        self.actor.load_state_dict(cp['model'])
        self.actor.eval()
    def bind(self,ref,frame):
        features=torch.as_tensor(prepare(ref.cpu().numpy())[0],device=ref.device)
        previous=ref.new_zeros(len(frame),NA)
        @torch.no_grad()
        def act(s,r):
            x=obs(s,features[frame],previous)
            cmd,u=self.actor.command(self.actor(x),previous,r)
            previous.copy_(u)
            return cmd
        return act

class FootSensors:
    def __init__(self,e):
        self.e=e
        self.indices=[e.links.index(k+'_ankle_roll') for k in ('left','right')]
        boxes=[]
        for k in self.indices:
            col=e.data['bodies'][e.links[k]]['colliders'][0]
            pts=col['points_h1']
            half=col['dims_usd'][0]/2
            boxes.append([[pts[t][0],y,pts[t][2]] for t in ('heel','toe') for y in (-half,half)])
        self.local=e.initial.new_tensor(boxes)
    def advance(self,cmd):
        e=self.e
        target=cmd.clamp(e.limits[:,0],e.limits[:,1])
        e.robot.set_dof_position_targets(target[:,e.write_order].contiguous(),e.ids)
        force=0.
        for _ in range(4):
            e.sim.step(render=False)
            force=force+e.contact.get_contact_force_matrix(e.dt)[e.feet,0,2]
        feet=e.robot.get_link_transforms()[:,self.indices]
        pos=convert(feet[:,:,:3]-e.origins[:,None])
        quat=convert(feet[:,:,3:],'quaternion')
        xyz=quat[:,:,None,1:].expand(-1,-1,4,-1)
        a=torch.linalg.cross(xyz,self.local[None])*2
        sole=pos[:,:,None]+self.local+quat[:,:,None,:1]*a+torch.linalg.cross(xyz,a)
        return e.state(),sole,force*.25

def signals(sole,force,ref,last,near):
    h=sole[...,2].amin(-1)
    z=ref[...,2].amin(-1)
    close=(sole[...,2]<.01)&(force[:,:,None]>5.)
    support=close&near
    speed=(sole[...,:2]-last[...,:2]).norm(dim=-1)*30
    swing=z>.03
    clear=(force<5.)&(h>.015)
    return h,z,close,support,speed,swing,clear

def foot_reward(sole,force,ref,last,near,v_error,brake):
    h,z,close,support,speed,swing,clear=signals(sole,force,ref,last,near)
    want=(z/.030).clamp(0.,1.)
    position=(sole[...,:2]-ref[...,:2]).square().sum(-1).mean(2)
    loss=torch.zeros_like(h[:,0])
    # A loaded foot should settle, not scrape along the ground or briefly unload to hide slip.
    tangential=(speed/(.085+speed)*support).sum(2)/support.sum(2).clamp_min(1)
    loss+=.43*tangential.sum(1)
    loss+=.18*((1.-want)*(force<5.)).sum(1)
    loss+=.48*(force.max(1).values<5.)
    loss+=.22*(1-torch.exp(-260*position)).sum(1)
    # Smooth height objective on every swing, plus explicit early-landing consequences.
    loss+=.30*(want*(1.-torch.exp(-1300*(z-h).square()))).sum(1)
    loss+=.50*(want*((.025-h)/.025).clamp(0,1)).sum(1)
    loss+=.26*(want*(force>5.)).sum(1)
    loss+=.10*(swing&~clear).float().sum(1)
    loss+=.58*brake*(1.-torch.exp(-32.*v_error.square()))
    return loss,close

def foot_diagnostics(trace,x,ref):
    """Compute statistics on the measured prefix. Each foot counts separately."""
    sole=trace['sole'][:,0].numpy()
    force=trace['contact'][:,0,:,:,2].mean(1).numpy()
    state=trace['s1'][:,0].numpy()
    n=len(state)
    active=min(n,len(x)-61)
    near=(sole[...,2]<.01)&(force[:,:,None]>5)
    mask=near[:-1]&near[1:]
    slip=np.linalg.norm(np.diff(sole[...,:2],axis=0),axis=-1)[mask]*30.
    z=ref[1:active+1,...,2].min(-1)
    h=sole[:active,...,2].min(-1)
    want=z>.03
    clear=(h>.015)&(force[:active]<5)
    braking=brake_mask(x)[1:n+1]
    dv=np.linalg.norm(state[:,7:9]-x[1:n+1,12:14],axis=1)
    def mean(y):return float(y.mean()) if len(y) else None
    return dict(close_contact_mps=mean(slip),slip_samples=int(len(slip)),slip_sum=float(slip.sum()),
        target_clear_foot_frames=int(want.sum()),actual_clear_in_swing=int((want&clear).sum()),
        swing_height_mae_m=mean(abs(z-h)[want]),brake_mps=mean(dv[braking]),brake_frames=int(braking.sum()),
        brake_total=int(brake_mask(x).sum()),brake_sum=float(dv[braking].sum()),
        target_stance_foot_frames=int((z<.005).sum()),loaded_in_stance=int(((z<.005)&(force[:active]>5)).sum()),
        hold_entry_mps=None if n!=len(x)-1 else float(np.linalg.norm(state[-60:-51,7:9],axis=1).mean()),
        active_sole_error_xy_m=float(np.linalg.norm(sole[:active,...,:2]-ref[1:active+1,...,:2],axis=-1).mean()))
