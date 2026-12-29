"""M1–M8 gates fixed before testing. Evaluate even a failed prefix; never pad it."""
import numpy as np
import torch
from .motion_library import geometry


def longest(mask):
    edges=np.diff(np.r_[0,mask.astype(int),0])
    return int((np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)).max(initial=0))


def score(key,t,lib,*,family=None,heading=None):
    family=family or key
    x,_=lib.get(key)
    s=t['s1'][:,0].numpy()
    n=len(s)
    if not np.isfinite(s).all() or not torch.equal(t['s'][1:],t['s1'][:-1]):
        raise RuntimeError('Nonfinite or discontinuous trajectory')
    terminated=bool(t['term'].any() or n!=len(x)-1)
    r=x[1:n+1]
    feet,_,targets,_=geometry(x)
    sole=t['sole'][:,0].numpy()
    contact=t['contact'][:,0,:,:,2].mean(1).numpy()>5
    z=sole[...,2].min(-1)
    support=contact[1:]&contact[:-1]
    slip=np.linalg.norm(np.diff(sole[...,:2],axis=0),axis=-1).mean(-1)*30
    slip=float(slip[support].mean()) if support.any() else None
    err=np.linalg.norm(s[:,:2]-r[:,:2],axis=1)
    q=np.abs(np.rad2deg(s[:,13:44]-r[:,18:49]))
    w,i,j,k=s[:,3:7].T
    yaw=np.rad2deg(np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k)))
    axis=sole[:,:,2:,:2].mean(2)-sole[:,:,:2,:2].mean(2)
    footyaw=np.rad2deg(np.arctan2(axis[:,:,1],axis[:,:,0]))
    # Ground projection of the ankle from the heel/toe midpoint and signed offset.
    mid=sole[...,:2].mean(2)
    final_errors=np.linalg.norm(mid[-1]-targets[-1,:,:,:2].mean(1),axis=-1)
    bad=[]
    m=dict(steps=n,planned=len(x)-1,terminated=terminated,min_z_m=float(s[:,2].min()),
           q_deg=float(q.mean()),peak_deg=float(q.max()),xy_m=float(err.mean()),p95_m=float(np.quantile(err,.95)),
           contact_slip_mps=slip,unsupported=int((~contact.any(1)).sum()),
           last_xy_m=s[-1,:2].tolist(),target_xy_m=x[-1,:2].tolist(),
           last_yaw_deg=float(yaw[-1]),last_feet_deg=footyaw[-1].tolist(),
           last_foot_error_m=final_errors.tolist(),max_foot_height_m=z.max(0).tolist(),
           hold_mps=None if terminated else float(np.linalg.norm(s[-60:,7:9],axis=1).mean()))
    if terminated:bad.append('termination')
    if m['q_deg']>10 or m['xy_m']>.15 or m['p95_m']>.30:bad.append('tracking')
    if slip is None or slip>.10 or m['unsupported']:bad.append('support')
    if not terminated:
        if m['hold_mps']>.05 or not contact[-60:].all() or s[-30:,2].mean()<=.90:bad.append('finish')
        if err[-1]>.05 or final_errors.max()>.05:bad.append('placement')
        target=(45 if key=='M8' else 0) if heading is None else heading
        if abs(yaw[-1]-target)>10 or np.abs(footyaw[-1]-target).max()>10:bad.append('heading')
    events=[]
    for ev in lib.clips[key]['events']:
        a,b,j=ev['start'],ev['end'],ev['foot']
        if n<=a:
            events.append(dict(reached=False,passed=False))
            continue
        win=slice(a,min(n,b))
        air=(z[win,j]>.015)&~contact[win,j]&contact[win,1-j]
        length=longest(air)
        height=float(z[win,j].max())
        knee=float(np.rad2deg(s[win,13+8+j*13]).max())
        landed=n>=b+6 and bool(contact[b+2:b+6].all())
        error=None if not landed else float(np.linalg.norm(mid[b+2:b+6,j].mean(0)-targets[b,j,:,:2].mean(0)))
        ok=landed and error<=.05 and height>.025 and length>=4 and bool(contact[win,1-j].all())
        if family=='M1':ok=ok and length>=60
        if family=='M2':ok=ok and height>=.12 and knee>=55
        events.append(dict(reached=True,side=['left','right'][j],lift_m=height,knee_deg=knee,
                           consecutive_clear=length,landed=landed,landing_error_m=error,passed=bool(ok)))
    if not all(e['passed'] for e in events):bad.append('events')
    m.update(events=events,passed=not bad,fail=bad)
    return m
