"""H1 L adapter. The actor receives neither motion IDs nor curriculum labels."""
import torch
from torch import nn
from .u41 import Actor, NA, obs as original, errors as old_errors
from .u43 import prepare
from .u44 import Policy as Parent, mlp44
from eval443 import MODEL, CHECKPOINT, digest

TWIST = [j+i for j in (13,44,90,121) for i in (15,28)]
NOBS = 289


def relative(s,row):
    """First two columns of R_ref.T @ R_actual. Identity gives four zeros."""
    w,x,y,z = s[:,3:7].unbind(-1)
    ex = torch.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),1)
    ey = torch.stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)),1)
    basis = row[:,3:12].reshape(-1,3,3)
    a,b = torch.bmm(torch.stack((ex,ey),1),basis).unbind(1)
    return torch.stack((b[:,2],a[:,2],a[:,1],1-a[:,0]),1)


def errors(s,row):
    return old_errors(s,row)[0], relative(s,row)


def obs(s,row,prev):
    # Preserve absolute gravity components and the entire original teacher input.
    return torch.cat((original(s,row,prev), (relative(s,row)*4).clamp(-5,5), row[:,9:11]*4),1)


class Policy(Actor):
    def __init__(self):
        super().__init__(NOBS)
        self.net = mlp44(NOBS,NA,'L')
        self.register_buffer('gain', torch.tensor(0.))
        self.register_buffer('twist', torch.tensor(TWIST))

    def adapt(self,x):
        # A bounded, separately learned path. Upper-body PD still uses next q,dq.
        sig = x.index_select(1,self.twist)
        return x.index_copy(1,self.twist,.5*self.gain*torch.tanh(2*sig))

    def forward(self,x):
        return self.net(self.adapt(x))


@torch.no_grad()
def initialize(device):
    assert digest(CHECKPOINT)==MODEL
    cp=torch.load(CHECKPOINT,weights_only=True,map_location='cpu')
    teacher=Parent('L')
    teacher.load_state_dict(cp['model'])
    teacher.requires_grad_(False).eval()
    actor=Policy()
    critic=mlp44(NOBS+4,1,'L')
    for net,src in ((actor.net,teacher.net.state_dict()),(critic,cp['critic'])):
        for key,v in net.state_dict().items():
            if key!='0.weight':
                v.copy_(src[key])
                continue
            v.zero_()
            v[:,:283].copy_(src[key][:,:283])
            v[:,TWIST]=0.
            if net is critic:
                v[:,NOBS:].copy_(src[key][:,283:])
    for k in ['index','amp','lead']:
        assert torch.equal(getattr(teacher,k),getattr(actor,k))
    return [net.to(device) for net in (actor,critic,teacher)]


class U444:
    def __init__(self,file,device):
        ck=torch.load(file,map_location='cpu',weights_only=True)
        assert ck['schema']=='u444.1' and ck['parent']==MODEL and ck['nobs']==NOBS
        self.actor=Policy()
        self.actor.load_state_dict(ck['model'],strict=True)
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
