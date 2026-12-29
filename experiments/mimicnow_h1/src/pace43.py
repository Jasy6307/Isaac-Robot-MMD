"""Optional U4.3 training-only variation. Validation and inference use the sealed inputs."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .motion_library import geometry,validate
from .robot import load

def retime(x,requested):
    """Resample a training demonstration with a new clock and preserve planned flight."""
    assert .55<=requested<=1.15
    qlim=np.asarray([j['velocity'] for j in load()['joints']])
    n=len(x)-61
    base=x[:n+1]
    factor=float(np.max(abs(base[:,49:])/qlim))
    steps=max(round(n/requested),int(np.ceil(n*factor)))
    if steps==n:return x.copy()
    rate=n/steps
    t=np.linspace(0,n,steps+1)
    old=np.arange(n+1)
    y=np.zeros((steps+61,80),dtype=np.float32)
    z=y[:steps+1]
    for j in range(80):z[:,j]=np.interp(t,old,base[:,j])
    rot=Rotation.from_matrix(base[:,3:12].reshape(-1,3,3))
    z[:,3:12]=Slerp(old,rot)(t).as_matrix().reshape(-1,9)
    before=geometry(base)[2][...,2].min((1,2))
    after=geometry(z)[2][...,2].min((1,2))
    dz=np.interp(t,old,before)-after
    z[:,2]+=dz
    z[:,12:18]*=rate
    z[:,49:]*=rate
    z[:-1,14]+=np.gradient(dz)[:-1]*30
    z[0,:12]=x[0,:12]
    z[-1]=x[-1]
    y[steps+1:]=x[-1]
    _,qa=validate(y)
    assert qa['sole_min_m']>=-.00002
    return y

def brake_guide(x):
    """Predict the velocity and location of a gradual stop for a fast moving window end.

    Position in metres, velocity in m/s, and a confidence weight. This is a training
    reward guide, never used for evaluation, initial conditions, or the PD targets.
    """
    n=len(x)-61
    result=np.zeros((len(x),5),np.float32)
    end_speed=float(np.linalg.norm(x[n,:2]-x[n-2,:2])*15.)
    weight=np.clip((end_speed-.45)/.75,0.,1.)
    if weight==0:return result
    # Fit the approach with a cubic Hermite curve ending at the original
    # final position at rest, constrained to start at the original pose/speed.
    start=max(0,n-18)
    duration=(n-start)/30.
    s=np.linspace(0,1,n-start+1)[:,None]
    v0=x[start,12:14]
    delta=x[n,:2]-x[start,:2]
    result[start:n+1,:2]=x[start,:2]+(s*s*(3-2*s))*delta+duration*s*(1-s)**2*v0
    result[start:n+1,2:4]=(6*s*(1-s))*delta/duration+(1-s)*(1-3*s)*v0
    result[start:n+1,4]=weight*(.3+.7*s[:,0])
    result[n+1:,:2]=x[n,:2]
    result[n+1:n+10,4]=weight
    return result
