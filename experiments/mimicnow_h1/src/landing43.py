"""Training reward for windows cut off in mid-stride. No clip labels or inference inputs."""
import numpy as np
import torch

def landing_hint(x,soles):
    """Predict the missing braking step from terminal speed and the last support points."""
    n=len(x)-61
    delta=x[n,:2]-x[max(0,n-6),:2]
    speed=np.linalg.norm(delta)*5.
    hint=np.zeros(5,np.float32)
    if speed<=.55:return hint
    direction=delta/np.linalg.norm(delta)
    base=x[n,:2]
    support=soles[n][soles[n,...,2].min(1)<.01]
    # If even the front edge of the last support is far behind the endpoint,
    # encourage one foot to land nearer to it during deceleration.
    behind=-np.max((support[...,:2]-base)@direction) if len(support) else .18
    weight=np.clip((behind-.02)/.13,0,1)*np.clip((speed-.55)/.6,0,1)
    hint[:2]=base+.025*direction
    hint[2:4]=direction
    hint[4]=weight
    return hint

def landing_reward(hint,remaining,foot,force,state):
    """Broad reach reward before impact, foot loading and stable capture after it."""
    approach=((17.-remaining)/9.).clamp(0.,1.)
    loading=((10.-remaining)/7.).clamp(0.,1.)
    hold=remaining<=0
    active=hint[:,4]*approach
    xy=foot[...,:2].mean(dim=2)
    error=xy-hint[:,None,:2]
    dist=error.square().sum(-1)
    lag=-(error*hint[:,None,2:4]).sum(-1)
    low=foot[...,2].amin(2).clamp_min(0.)
    firm=(force/120.).clamp(0,1)
    reach=2.2/(1.+6.*dist)+1.1/(1.+58.*dist)
    reach-=1.8*lag.clamp(0.,1.0)
    touch=firm*torch.exp(-20.*dist-90.*low.square())
    best=(reach+1.4*loading[:,None]*touch).max(dim=1).values
    capture=state[:,:2]+.20*state[:,7:9]-hint[:,:2]
    control=1./(1.+30.*capture.square().sum(1))
    return active*(best+loading*control+hold*.8*control)
