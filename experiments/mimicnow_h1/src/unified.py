"""One reference-conditioned feedback law. No motion IDs or external teachers at inference."""
import torch
from .d20_loop import Policy
from .fusion import FusionActor
from .lower_policy import ExtendedActor
from .support import action


def describe(ref):
    r=ref.detach().cpu().double()
    xy=r[:,:2]-r[0,:2]
    knees=r[:,[26,39]]
    swing=(knees[:,0]-knees[:,1]).abs()
    return torch.cat((torch.ones(1,dtype=r.dtype),xy[-1],xy[-1].abs(),xy[-1].square(),
                      xy.amax(0),xy.amin(0),r[-1,6:7],swing.max()[None],
                      swing.mean()[None],swing.square().mean()[None],r[:,12:14].abs().amax(0)))


class Unified:
    def __init__(self,path,device):
        cp=torch.load(path,map_location='cpu',weights_only=True)
        base=FusionActor(ExtendedActor(),cp['preview'],cp['gain'])
        base.load_state_dict(cp['base'])
        self.net=Policy(base).to(device).eval().requires_grad_(False)
        self.weights=cp['weights']
        self.gate=cp['gate']
        self.device=device

    def bind(self,ref,frame):
        x=describe(ref)
        w=float((x@self.gate).clamp(0,1))
        vector=(x@self.weights).float().to(self.device)
        p=vector[:32].view(1,-1)
        torch.nn.utils.vector_to_parameters(vector[32:],self.net.feedback.parameters())
        self.mix=w
        def act(s,r):
            future=ref[(frame+1+self.net.base.lookahead).clamp_max(len(ref)-1)]
            prior=self.net.base(s,r,future)
            target=action(self.net,s,r,future,p)
            return torch.lerp(prior,target,w)
        return act
