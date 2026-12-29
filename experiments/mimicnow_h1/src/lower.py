"""H1 lower body tasks, feet in the H1 (+X forward, +Y left) frame."""
import torch
from .c_reference import reference as upper, smooth
from .spec import pack


def reference(level, device):
    if level<3:
        return upper(level,device)
    t = torch.arange({3:241,4:301,5:361}[level],device=device)/30
    q = t.new_zeros(len(t),31)
    q[:,12],q[:,25] = .59,-.59
    p = t.new_zeros(len(t),3)
    p[:,2] = .92853
    if level==3:
        a = smooth((t-.7)/1.8)-smooth((t-3.5)/1.8)
        for j in (7,20):
            q[:,j],q[:,j+1],q[:,j+2] = -.53*a,1.0*a,-.47*a
        p[:,0] = -.01*a
        p[:,2] -= .794*(1-torch.cos(.5*a))+.058*torch.sin(.5*a)
    else:
        shift = torch.zeros_like(t)
        for i in range(4):
            start = .2 + (1.9 if level==4 else 2.4)*i
            u = t-start
            length = 1.9 if level==4 else 2.4
            shift += (-1)**i*(smooth(u/.83)-smooth((u-length+.83)/.83))
            if level==5:
                lift = smooth((u-.76)/.24)-smooth((u-1.04)/.24)
                j = 20 if i%2==0 else 7
                q[:,j] -= .36*lift
                q[:,j+1] += .69*lift
                q[:,j+2] -= .33*lift
        roll = (.081 if level==4 else .113*.83)*shift
        p[:,1] = .794*torch.sin(roll)
        p[:,2] -= .794*(1-torch.cos(roll))
        for j in (6,19):
            q[:,j],q[:,j+4] = roll,-roll
    v,qd = [torch.gradient(z,spacing=1/30,dim=0)[0] for z in (p,q)]
    v[-61:] = 0.
    qd[-61:] = 0.
    return pack("reference",p=p,matrix=torch.eye(3,device=device).flatten().expand(len(t),9),
                v=v,omega=v*0,q=q,qd=qd)


def demo(s,r,params):
    q = r[:,18:49]+.048*r[:,49:]
    q[:,2]=.023
    k,scale,lead,hip = params.T
    y = r[:,1]
    for j in (6,19):
        q[:,j] = (scale*y+lead*r[:,13])/.794
        q[:,j+4] = -q[:,j]+k*(s[:,1]-y+.28*s[:,8])
        q[:,j+1] += hip*r[:,j+2+18]
        q[:,j+3] += (2.5*(s[:,0]-r[:,0]+.24*(s[:,7]-r[:,12]))).clamp(-.14,.14)
        swing = ((r[:,18+j+2]-r[:,18+27-j]).clamp_min(0)*6).clamp_max(1)
        leg = (s[:,1]+.05*s[:,8])/.794
        q[:,j] = torch.lerp(q[:,j],leg+2*s[:,4]+.06*s[:,10],swing)
        q[:,j+4] = torch.lerp(q[:,j+4],-leg,swing)
        pitch = (s[:,0]+.05*s[:,7])/.794
        q[:,j+1] += swing*(pitch-2*s[:,5]-.06*s[:,11]+hip)
        q[:,j+3] = torch.lerp(q[:,j+3],-.48*q[:,j+2]-pitch-hip,swing)
    return q
