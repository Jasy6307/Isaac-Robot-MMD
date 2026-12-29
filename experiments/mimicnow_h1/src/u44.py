"""Warm-started U4.4 PPO actors, feedback curriculum, and frequent reset reward."""
from pathlib import Path
import torch
from torch import nn
from .u41 import Actor,NA,obs,errors
from .u43 import foot_reward,prepare
from bank44 import CP,ROOT,HASH,digest,read

WIDTHS={'S':(256,192,128),'M':(512,384,256),'L':(1024,768,512)}
def mlp44(n,out,size):
    a,b,c=WIDTHS[size]
    return nn.Sequential(nn.Linear(n,a),nn.ELU(),nn.Linear(a,b),nn.ELU(),nn.Linear(b,c),nn.ELU(),nn.Linear(c,out))

class Policy(Actor):
    def __init__(self,size):
        super().__init__(283)
        if size!='S':self.net=mlp44(283,15,size)

@torch.no_grad()
def inherit(model,state):
    """Copy the old subnet exactly, zero its new incoming edges. Extra units
    have distinct, live inputs so the new output edges can learn immediately."""
    for name,dst in model.state_dict().items():
        original=state[name]
        if original.shape==dst.shape:
            dst.copy_(original)
        elif dst.ndim==1:
            dst[:len(original)]=original
        else:
            rows,cols=original.shape
            dst[:rows].zero_()
            dst[:rows,:cols]=original

def models(size,device):
    assert digest(CP)==HASH
    freeze=read(CP.parent/'freeze.json')
    source=Path(freeze['source'])
    assert digest(source)==freeze['candidate_sha256']
    obj=torch.load(source,weights_only=True,map_location='cpu')
    parent=torch.load(CP,weights_only=True,map_location='cpu')
    assert parent['nobs']==283 and all(torch.equal(v,obj['model'][k]) for k,v in parent['model'].items())
    actor=Policy(size)
    teacher=Policy('S')
    teacher.load_state_dict(parent['model'])
    teacher.requires_grad_(False).eval()
    critic=mlp44(287,1,size)
    inherit(actor,parent['model'])
    inherit(critic,obj['critic'])
    return [m.to(device) for m in (actor,critic,teacher)]

class U44:
    def __init__(self,file,device):
        cp=torch.load(file,weights_only=True,map_location='cpu')
        assert cp['schema']=='u44.1' and cp['parent']==HASH
        self.actor=Policy(cp['size'])
        self.actor.load_state_dict(cp['model'])
        self.actor.to(device).eval()
    def bind(self,ref,frame):
        table=torch.as_tensor(prepare(ref.detach().cpu().numpy())[0],device=ref.device)
        prev=ref.new_zeros(len(frame),NA)
        @torch.no_grad()
        def step(s,r):
            cmd,u=self.actor.command(self.actor(obs(s,table[frame],prev)),prev,r)
            prev.copy_(u)
            return cmd
        return step

def sampling(method,old,base,current,foundation):
    # Half of resets on new clips. Redistribute part of the old quota on D only.
    new=~old
    def norm(v):return v.float()/v.float().sum().clamp_min(1.e-7)
    if method=='A':return norm(new)
    hard=old*(.05+1.-base)
    p=.50*norm(new)+.30*norm(old)+.15*norm(hard)+.05*norm(foundation)
    if method=='D':
        loss=(base-current).clamp_min(0)*old
        p=p-.15*norm(old)+.15*norm(loss+.001*old)
    return norm(p)

def privileged(x,remain):
    aux=torch.stack((remain/60.,(60-remain).clamp_min(0)/30.,(30-remain).clamp_min(0)/15.,
                     (10-remain).clamp_min(0)*.4),-1)
    return torch.cat([x,aux],-1)

def rewards(z,features,foot,force,prev,u,idx,length,last,near):
    nxt=features[:,:348]
    sole=features[:,348:372].reshape(-1,2,4,3)
    err,tilt=errors(z,nxt)
    pos=err[:,0].square().sum(1)
    vel=err[:,1].square().sum(1)
    rot=tilt.square().sum(1)
    av=err[:,2].square().sum(1)
    j=(z[:,13:44]-nxt[:,18:49]).square().mean(1)
    jv=(z[:,44:]-nxt[:,49:80]).square().mean(1)
    hold=idx>length-60
    reward=(.30*torch.exp(-64*pos)+.16*torch.exp(-2.0*vel)+.16*torch.exp(-10*rot)
           +.14*torch.exp(-46*j)+.06*torch.exp(-.20*av)+.04*torch.exp(-.4*jv)+.10
           +hold*(.27*torch.exp(-110*vel)+.18*torch.exp(-520*pos))
           -.042*(u-prev).square().mean(1)-.024*u.square().mean(1))
    term=(pos>.48**2)|(rot>1.2)|(err[:,0,2]<-.21)
    end=idx>=length
    reset_mask=term|end
    reward+=end.float()*(~term)*2-term.float()*2
    reward+=.15*torch.exp(-150*pos)+.09*torch.exp(-7*vel)
    reward+=hold*(.27*torch.exp(-230*vel)+.30*torch.exp(-950*err[:,0,:2].square().sum(1)))
    reward+=end*(~term)*3.*torch.exp(-420*err[:,0,:2].square().sum(1))
    brake=features[:,372].bool()
    dv=err[:,1,:2].norm(dim=1)
    loss,near=foot_reward(foot,force,sole,last,near,dv,brake)
    last=foot
    entry=hold&(idx<=length-51)
    weight=1.
    reward+=weight*(.35-loss+.35*entry*torch.exp(-95*dv.square()))
    # Reward dynamic stability around the transition into the held pose.
    stopping=brake|entry|((idx<=length-60)&(idx>=length-68))
    reward+=stopping*(.55*torch.exp(-60.*dv.square())+.25*torch.exp(-430.*pos))
    reward+=.28*torch.exp(-130*pos-11*rot)+.12*torch.exp(-6*vel)
    clearance=foot[...,2].amin(-1)
    must_clear=sole[...,2].amin(-1)>.030
    reward-=.30*(must_clear*((.022-clearance)/.022).clamp(0,1)).sum(1)
    # Reward the full rising and falling trajectories. The original
    # narrow Gaussian saturates when a high kick ends too early.
    zref=sole[...,2].amin(-1)
    amount=((zref-.005)/.025).clamp(0,1)
    diff_h=(clearance-zref).abs()
    accuracy=(1.+diff_h/(.012+.12*zref.clamp_min(0))).reciprocal()
    early=(force/40.).clamp(0,1)
    reward+=(amount*(1.05*accuracy-.48*early)).sum(1)
    reward-=.5*(diff_h/.15).clamp_max(1.).sum(1)
    # A short preview of the horizontal capture-point error
    # rewards bringing momentum back over the support foot.
    capture=err[:,0,:2]+.28*err[:,1,:2]
    reward+=.85*torch.exp(-310*capture.square().sum(1))
    reward+=.42*torch.exp(-26*rot)+.24*torch.exp(-.45*av)
    reward+=1.5*end*(~term)-3.*term
    # Lateral/heading control during cuts and velocity reversals.
    turn=(nxt[:,17].abs()*.50).clamp_max(1.)
    fast=(nxt[:,12:14].norm(dim=1)-.65).clamp(0,1)
    reward+=(.16+.32*turn+.23*fast)*torch.exp(-16*rot-9*err[:,1,1].square())
    reward+=.22*torch.exp(-150*pos-6*vel)+.18*torch.exp(-30*dv.square())
    reward+=.25*hold*torch.exp(-650*err[:,0,:2].square().sum(1))
    # Keep informative gradients when the narrow capture reward
    # saturates, including the approach to fast foot switches.
    look=err[:,0,:2]+.23*err[:,1,:2]
    stable=1./(1.+32.*look.square().sum(1)+7.*rot)
    reward+=.7+1.45*stable+.55*torch.exp(-450.*err[:,0,2].square())
    reward+=.48*torch.exp(-10.*tilt[:,:2].square().sum(1)-.22*av)
    reward+=.42*torch.exp(-10.*pos-1.4*vel)-term*6.

    return reward,reset_mask,near
