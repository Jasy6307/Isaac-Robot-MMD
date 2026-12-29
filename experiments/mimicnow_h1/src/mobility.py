"""D2 first batch. Construction uses the audited leg geometry, no policy output."""
import numpy as np
from .robot import load

HZ = 30
NAMES = ["单脚站立 2 秒", "交替高抬膝", "向前迈一步", "向后迈一步",
         "向左横移一步", "向右横移一步", "连续向前四步", "原地左转 45°"]


def ease(u):
    x = np.clip(u,0,1)
    return x**3 * (10 + x*(-15 + 6*x))


def rotate(v, angle):
    c,s = np.cos(angle), np.sin(angle)
    return np.stack((v[...,0]*c-v[...,1]*s,v[...,0]*s+v[...,1]*c),axis=-1)


def leg_ik(p, yaw, ankle, heading, joints):
    """Solve Z,-X,Y,Y,Y,-X for a level foot at a specified world yaw."""
    hip,_,_,a,b,_ = [np.array(j["offset"]) for j in joints]
    xy = rotate(ankle[:,:2]-p[:,:2]-rotate(hip,yaw), -heading)
    depth = p[:,2]+hip[2]-ankle[:,2]
    down = np.sqrt(depth**2+xy[:,1]**2-(a[1]+b[1])**2)
    roll = np.arctan2(a[1]+b[1],down)-np.arctan2(xy[:,1],depth)
    l,h = [np.hypot(v[0],v[2]) for v in (a,b)]
    cosine = (xy[:,0]**2+down**2-l*l-h*h)/(2*l*h)
    if np.abs(cosine).max()>1+1e-7:
        raise ValueError("Unreachable ankle")
    bend = np.arccos(cosine.clip(-1,1))
    beta = np.arctan2(a[0],-a[2])
    knee = bend-beta+np.arctan2(b[0],-b[2])
    pitch = beta-np.arctan2(h*np.sin(bend),l+h*np.cos(bend))-np.arctan2(xy[:,0],down)
    return np.column_stack((heading-yaw,roll,pitch,knee,-pitch-knee,-roll))


def generate(k):
    data = load()
    # Each event specifies a floating foot, its landing displacement, and yaw.
    if k not in range(1,9):
        raise ValueError(k)
    rest = np.array([data["bodies"][side+"_ankle_roll"]["rest"] for side in ("left","right")])
    rest[:,2] -= .003
    events = []
    for i in range({2:4,7:4,8:2}.get(k,1)):
        foot = (1-i%2) if k not in (5,8) else i%2
        step = rest[foot,:2].copy()
        heading = 0.
        if k in (3,4):
            step[0] += .20 if k==3 else -.20
        if k in (5,6):
            step[1] += .12 if k==5 else -.12
        if k==7:
            step[0] += min(i+1,3)*.18
        if k==8:
            heading = np.pi/4
            step = rotate(step,heading)
        start = 1.4+i*(1.8 if k==7 else 2.2)
        end = start + (3.2 if k==1 else 1.0)
        events.append(dict(foot=foot,start=round(start*HZ),end=round(end*HZ),
                           xy=step.tolist(),yaw=heading))
    return from_events(k,data,rest,events)


def from_events(k,data,rest,events):
    active = events[-1]["end"]+42
    t = np.arange(active+61)
    feet = np.broadcast_to(rest,(len(t),2,3)).copy()
    heads = np.zeros((len(t),2))
    p = np.zeros((len(t),3))
    yaw = np.zeros(len(t))
    # Smooth double-support transfers to the next stance ankle, with flat swing soles.
    support = np.zeros(2)
    last = 10
    for ev in events:
        j,a,b = ev["foot"],ev["start"],ev["end"]
        stance = feet[a,1-j,:2] + rotate(np.array([.012,0.]),heads[a,1-j])
        p[:,:2] += ease((t-last)/(a-last))[:,None]*(stance-support)
        support = stance
        u = (t-a)/(b-a)
        ramp = ease(u)
        feet[:,j,:2] += ramp[:,None]*(ev["xy"]-feet[a,j,:2])
        heads[:,j] += ramp*(ev["yaw"]-heads[a,j])
        rise = ev.get('lift_frames',15 if k==1 else 14)
        if 'lift_frames' in ev and not 0 < rise <= (b-a)/2:
            raise ValueError('Invalid lift duration')
        lift = ease((t-a)/rise)-ease((t-b+rise)/rise)
        feet[:,j,2] += {1:.075,2:.18}.get(k,.065)*lift
        if k==2:
            feet[:,j,0] += .10*lift
        last = b
    if k==8:
        yaw = .5*heads.sum(1)
    final = feet[-1,:,:2].mean(0)-rotate(rest[:,:2].mean(0),yaw[-1])
    p[:,:2] += ease((t-last)/32)[:,None]*(final-support)
    # Lower the pelvis smoothly for long strides without stretching the legs.
    p[:,2] = data["bodies"]["pelvis"]["rest"][2]-.003
    for j,idx in enumerate((5,18)):
        hip = np.array(data["joints"][idx]["offset"])
        dxy = feet[:,j,:2]-p[:,:2]-rotate(hip,yaw)
        ceiling = feet[:,j,2]-hip[2]+np.sqrt(.793**2-(dxy*dxy).sum(1))
        p[:,2] = np.minimum(p[:,2],ceiling)
    from scipy.ndimage import gaussian_filter1d
    p[:,2] = np.minimum(p[:,2],gaussian_filter1d(p[:,2],1.5))
    q = np.zeros((len(t),31))
    q[:,12],q[:,25] = .59,-.59
    for j,idx in enumerate((5,18)):
        q[:,idx:idx+6] = leg_ik(p,yaw,feet[:,j],heads[:,j],data["joints"][idx:idx+6])
    c,s = np.cos(yaw),np.sin(yaw)
    z = np.zeros_like(c)
    R = np.column_stack((c,-s,z,s,c,z,z,z,z+1))
    v,w,qd = [np.gradient(x,1/HZ,axis=0) for x in (p,yaw,q)]
    state = np.column_stack((p,R,v,z,z,w,q,qd)).astype('float32')
    return state,feet,heads,events
