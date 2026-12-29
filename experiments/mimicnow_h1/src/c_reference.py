"""Procedural 30 Hz references. Include t=0 and exactly 60 extra hold steps."""
import torch
from .spec import pack


def smooth(u):
    x = u.clamp(0,1)
    return x**3*(10-15*x+6*x*x)


def reference(level, device):
    t = torch.arange((5,6,8)[level]*30+61,device=device)/30
    q = t.new_zeros(len(t),31)
    q[:,12],q[:,25] = .59,-.59
    if level==1:
        up = smooth((t-1)/2)-smooth((t-4)/2)
        # Match shoulder height using pitch and mirrored yaw, leaving pitch headroom.
        q[:,11] = q[:,24] = -1.27*up
        q[:,13],q[:,26] = -.37*up,.37*up
    if level==2:
        for j,sign,start in [(11,1,.3),(24,-1,4.1)]:
            u = t-start
            up = smooth(u/.95)-smooth((u-2.45)/.95)
            wave = torch.sin((u-.95)*2*torch.pi/.75)*(smooth((u-.8)/.3)-smooth((u-2.3)/.3))
            q[:,j] = -1.37*up
            q[:,j+3] = -sign*(1.05*up+.32*wave)
            q[:,j+5] = .34*wave
            q[:,3] += sign*.5*up
    qd = torch.gradient(q,spacing=1/30,dim=0)[0]
    qd[-61:] = 0.
    p = t.new_zeros(len(t),3)
    p[:,2] = .92853
    return pack("reference",p=p,matrix=torch.eye(3,device=device).flatten().expand(len(t),9),
                v=p*0,omega=p*0,q=q,qd=qd)


def seed_target(s,ref,gain=2.5):
    """Demonstration bootstrap for collecting safe local trajectories only."""
    q = ref[...,18:49]+.06*ref[...,49:]
    q[...,2] = .023+.055*(q[...,11].sin()+q[...,24].sin())
    for j in (11,24):
        q[...,j] += .43*torch.sin(q[...,j])
    balance = (s[...,0]+.24*s[...,7])*gain
    for j in (9,22):
        q[...,j] = balance.clamp(-.11,.11)
    return q
