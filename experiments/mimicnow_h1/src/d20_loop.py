"""D2 collection and real model/actor/value updates. No gradient through PhysX."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .c_models import World, critic
from .fusion_io import load_fusion
from .motion_library import MotionLibrary


class Replay:
    """Ring of full rollouts. A window includes only consecutive rows of one episode."""
    def __init__(self,capacity):
        self.capacity=capacity
        self.blocks=[]
        self.next=0

    def push(self,block):
        for w in (5,20):
            ep=block['episode']
            valid=ep[:len(ep)-w+1]==ep[w-1:]
            starts=torch.where(valid.flatten())[0]
            if not len(starts):
                raise RuntimeError('No intact replay windows')
            block[w]=starts
        if len(self.blocks)<self.capacity:
            self.blocks.append(block)
        else:
            self.blocks[self.next]=block
        self.next=(self.next+1)%self.capacity

    def sample(self,batch,window,keys):
        # Choose block independently of actor or task; windows are sampled within it.
        import random
        d=random.choice(self.blocks)
        valid=d[window]
        n=d['episode'].shape[1]
        index=valid[torch.randint(len(valid),(batch,),device=valid.device)]
        frame=index[None]+torch.arange(window,device=index.device)[:,None]*n
        return tuple(d[k].flatten(0,1)[frame] for k in keys)


class Policy(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
        self.feedback=nn.Sequential(nn.Linear(137,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),
                                    nn.Linear(128,31),nn.Tanh())
        nn.init.zeros_(self.feedback[-2].weight)
        nn.init.zeros_(self.feedback[-2].bias)

    def forward(self,s,r,future):
        # Fixed teacher; only the added residual is trainable.
        with torch.no_grad():
            seed=self.base(s,r,future)
        return seed+.05*self.feedback(torch.cat((s,r[:,18:]),-1))


class Loop:
    def __init__(self,env,runs,capacity,clips,library=None):
        self.e=env
        self.device=dev=env.device
        self.actor=Policy(load_fusion(runs/'fusion_v1/F1.pt',dev)).to(dev)
        self.world=World().to(dev)
        self.value=critic().to(dev)
        cp=torch.load(runs/'lower_train01/L5.pt',map_location='cpu',weights_only=True)
        self.world.load_state_dict(cp['world'])
        self.value.load_state_dict(cp['value'])
        self.wo=torch.optim.Adam(self.world.net.parameters(),lr=.0001,fused=True)
        self.po=torch.optim.Adam(self.actor.feedback.parameters(),lr=.0003,fused=True)
        self.vo=torch.optim.Adam(self.value.parameters(),lr=.0003,fused=True)
        self.replay=Replay(capacity)
        lib=MotionLibrary(library or runs/'stage_d_m01/library')
        self.bank=torch.tensor(lib.states,device=dev)
        self.clips=clips
        self.offset=torch.tensor([lib.clips[k]['offset'] for k in clips],device=dev)
        self.length=torch.tensor([lib.clips[k]['frames']-1 for k in clips],device=dev)
        self.which=torch.zeros(env.count,dtype=torch.long,device=dev)
        self.ends=self.which.clone()
        self.starts=self.which.clone()
        self.reset(env.ids)

    @torch.no_grad()
    def reset(self,ids):
        i=ids.long()
        choice=torch.randint(len(self.clips),(len(ids),),device=self.device)
        self.which[i]=choice
        self.starts[i]=self.offset[choice]
        self.ends[i]=self.length[choice]
        init=self.e.initial[i]
        init[:,13:44]=self.bank[self.starts[i],18:49]
        init[:,7:9]=torch.randn(len(i),2,device=self.device)*.008
        self.e.reset(ids,init)

    @torch.no_grad()
    def collect(self,steps):
        e=self.e
        buf={}
        for i in range(steps):
            s=e.state()
            index=self.starts+e.frame+1
            future=self.starts+torch.minimum(e.frame+1+self.actor.base.lookahead,self.ends)
            a=self.actor(s,self.bank[index],self.bank[future])
            row=e.advance(s,a+.002*torch.randn_like(a),self.ends)
            row.update(index=index,future=future)
            if not buf:
                buf={k:v.new_empty((steps,*v.shape)) for k,v in row.items()}
            for k,v in row.items():
                buf[k][i].copy_(v)
            ids=e.ids[e.done]
            if ids.numel():
                self.reset(ids)
        finite=torch.stack([torch.isfinite(buf[k]).all() for k in ('s','s1','contact','target')]).all()
        if not finite:
            raise FloatingPointError('Invalid physics transition')
        self.replay.push(buf)
        return int(buf['done'].sum()),int(buf['term'].sum())

    @staticmethod
    def update(opt,params,loss):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        return norm.detach()

    def model_step(self,batch):
        wm=self.world
        wm.net.requires_grad_(True)
        x,a,y=self.replay.sample(batch,5,('s','target','s1'))
        s=x[0]
        loss=0.
        for j in range(5):
            s=wm(s,a[j])
            loss=loss+F.smooth_l1_loss(s/wm.units,y[j]/wm.units)/5
        norm=self.update(self.wo,wm.net.parameters(),loss)
        wm.requires_grad_(False)
        return loss.detach(),norm

    def policy_step(self,batch):
        initial,ix,fx=self.replay.sample(batch,20,('s','index','future'))
        r,f=self.bank[ix],self.bank[fx]
        s=initial[0]
        states=[s]
        costs=[]
        self.value.requires_grad_(False)
        lim=self.e.limits
        for j in range(20):
            a=self.actor(s,r[j],f[j]).clamp(lim[:,0],lim[:,1])
            s=self.world(s,a)
            states.append(s)
            costs.append((s[:,13:44]-r[j,:,18:49]).square().sum(-1)
                        +.002*(s[:,44:]-r[j,:,49:]).square().sum(-1)
                        +10*(s[:,:3]-r[j,:,:3]).square().sum(-1)+2*s[:,4:7].square().sum(-1))
        z=torch.cat([torch.stack(states),torch.cat([r,r[-1:]])[:,:,18:]],-1)
        values=self.value(z).squeeze(-1)
        ret=values[-1]
        targets=[]
        for i in reversed(range(20)):
            ret=costs[i]/30+.983389*(.918063*ret+.081937*values[i+1])
            targets.append(ret.detach())
        norm=self.update(self.po,self.actor.feedback.parameters(),ret.mean())
        self.value.requires_grad_(True)
        loss=F.smooth_l1_loss(self.value(z[:-1].detach()).squeeze(-1),torch.stack(targets[::-1]))
        self.update(self.vo,self.value.parameters(),loss)
        return ret.detach().mean(),loss.detach(),norm

    def checkpoint(self):
        return dict(actor=self.actor.state_dict(),world=self.world.state_dict(),value=self.value.state_dict(),
                    optimizers=[opt.state_dict() for opt in (self.wo,self.po,self.vo)],clips=self.clips)
