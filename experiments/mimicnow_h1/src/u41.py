"""Shared U4.1 residual target policy. No motion IDs or per-clip parameters."""
import torch
import numpy as np
from torch import nn
from scipy.spatial.transform import Rotation
from .motion_library import geometry
from .robot import load

# Corrections control the waist and both legs. All other axes receive a PD preview.
IDX=[0,1,2,5,6,7,8,9,10,18,19,20,21,22,23]
NA=len(IDX)
def table(x):
    """Make look-ahead features in reference pelvis axes, including support geometry."""
    x=np.asarray(x,dtype=np.float32)
    R=x[:,3:12].reshape(-1,3,3)
    q=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
    init=np.concatenate([x[:,:3],q,x[:,12:]],axis=1)
    feet,rot,sole,com=geometry(x)
    z=sole[...,2].min(-1)
    body=(feet-x[:,None,:3])@R
    offset=((com-x[:,:3])[:,None,:]@R)[:,0,:2]
    features=[x[:,18:49],x[:,49:]*.14,(((x[:,12:15])[:,None,:]@R)[:,0]),x[:,17:18]*.4,
              np.minimum(1.,z*40),body[:,:,:2].reshape(len(x),4)*4,offset*12]
    for d in (5,12):
        t=np.arange(len(x))+d
        t=np.minimum(t,len(x)-1)
        delta=((x[t,:3]-x[:,:3])[:,None,:]@R)[:,0]
        features.extend([delta*3,(R[:,0,0]*R[t,1,0]-R[:,1,0]*R[t,0,0])[:,None],
                         (x[t,18:49]-x[:,18:49])[:,IDX],np.minimum(1.,z[t]*40),
                         ((feet[t]-feet)@R)[:,:,:2].reshape(len(x),4)*3,offset[t]*8])
    return np.column_stack([x,init,*features]).astype('f')

def mlp(n,out):
    return nn.Sequential(nn.Linear(n,256),nn.ELU(),nn.Linear(256,192),nn.ELU(),
                         nn.Linear(192,128),nn.ELU(),nn.Linear(128,out))

def errors(s,row):
    r=row[:,:80]
    w,x,y,z=s[:,3:7].unbind(-1)
    c,d=r[:,3],r[:,6]
    # R_ref^T R_measured, first two tilt components and sin/cos of heading error.
    xx=1-2*(y*y+z*z)
    yx=2*(x*y+w*z)
    tilt=torch.stack((2*(z*y+w*x),2*(z*x-w*y),c*yx-d*xx,1-c*xx-d*yx),-1)
    axis=r[:,3:12].reshape(-1,3,3)
    e=torch.stack([s[:,:3]-r[:,:3],s[:,7:10]-r[:,12:15],s[:,10:13]-r[:,15:18]],dim=1)
    err=torch.bmm(e,axis)
    return err,tilt

def obs(s,row,prev):
    err,tilt=errors(s,row)
    return torch.cat([err[:,0]*9,err[:,1]*1.6,err[:,2]*.38,tilt*4,
                      (s[:,13:44]-row[:,18:49])*5,(s[:,44:]-row[:,49:80])*.15,
                      prev*.65,row[:,155:]],dim=1).clamp(-5,5)

class Actor(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=mlp(n,NA)
        with torch.no_grad():
            self.net[-1].weight.mul_(.05)
            self.net[-1].bias.zero_()
        self.register_buffer('index',torch.tensor(IDX))
        self.register_buffer('amp',torch.tensor([.16,.18,.18]+[.15,.18,.22,.22,.135,.12]*2))
        self.register_buffer('lead',torch.tensor([max(0,j['kd']/j['kp']-.013) for j in load()['joints']]))
    def forward(self,x):
        return self.net(x)
    def command(self,a,prev,row):
        u=.68*a.clamp(-3.5,3.5)+.32*prev
        cmd=row[:,18:49]+row[:,49:80]*self.lead
        cmd.index_add_(1,self.index,self.amp*u)
        return cmd,u

class U41:
    def __init__(self,path,device):
        cp=torch.load(path,map_location='cpu',weights_only=True)
        assert cp['schema']=='u41.1'
        self.actor=Actor(cp['nobs']).to(device)
        self.actor.load_state_dict(cp['model'])
        self.actor.eval()
    def bind(self,ref,frame):
        features=torch.as_tensor(table(ref.cpu().numpy()),device=ref.device)
        previous=ref.new_zeros(len(frame),NA)
        @torch.no_grad()
        def act(s,r):
            x=obs(s,features[frame],previous)
            cmd,u=self.actor.command(self.actor(x),previous,r)
            previous.copy_(u)
            return cmd
        return act
