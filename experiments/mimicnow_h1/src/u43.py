"""Shared controller with heading, braking and support preview. 30 Hz references."""
import numpy as np
import torch
from .u41 import obs,Actor,NA
from .u42 import prepare as previous,foot_reward as previous_loss

def prepare(x):
    f,soles,b=previous(x)
    n=len(x)
    t=np.arange(n)
    R=x[:,3:12].reshape(-1,3,3)
    z=soles[...,2].min(-1)
    extras=[]
    for steps in (3,10,18):
        i=(t+steps).clip(max=n-1)
        future=(R.transpose(0,2,1)@R[i])[:,:,0]
        velocity=((x[i,None,12:15]@R)[:,0,:2])
        foot=((soles[i].mean(2)-x[i,None,:3])@R)[...,:2]
        extras.extend((velocity,x[i,17:18]*.45,future[:,1:2],future[:,0:1]-1.,
                       (1.-z[i]/.03).clip(0,1),foot.reshape(n,4)*3))
    return np.column_stack([f,*extras]).astype('f'),soles,b

def foot_reward(sole,force,ref,last,near,v_error,brake):
    loss,close=previous_loss(sole,force,ref,last,near,v_error,brake)
    # During planned flight remove the previous unconditional support loss.
    flight=ref[...,2].amin((1,2))>.002
    loss-=.48*flight*(force.max(1).values<5.)
    loss+=.16*flight*(force.max(1).values>=5.)
    return loss,close

class U43:
    def __init__(self,path,device):
        cp=torch.load(path,map_location='cpu',weights_only=True)
        assert cp['schema']=='u43.1'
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
