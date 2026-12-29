"""U2: mirror the full state and action consistently, interpolate feedback in motion space."""
import torch
from .unified import Unified,describe
from .symmetry import Mirror
from .robot import load
from .support import action


def features(r):
    x=describe(r)
    r=r.cpu().double()
    swing=r[:,39]-r[:,26]
    idx=torch.where(swing.abs()>.25)[0]
    side=swing[idx[0]].sign() if len(idx) else x.new_zeros(())
    # Peak differences identify swing cycles without using clip length or names.
    active=swing.abs()>.35
    cycles=(active[1:]&~active[:-1]).sum()
    return torch.cat((x[[1,2,7,8,9,10,11,12,13,15,16]]/
        x.new_tensor([.09,.055,.12,.08,.12,.08,.45,.45,.2,.35,.35]),
        torch.stack((side,cycles*.75))))


def basis(x,centers):
    return torch.softmax(-((x[...,None,:]-centers)**2).sum(-1)*3,dim=-1)


class U2(Unified):
    def __init__(self,path,device):
        super().__init__(path,device)
        cp=torch.load(path,map_location='cpu',weights_only=True)
        self.centers=cp['centers']
        self.fixed=cp['fixed']
        self.adjust=cp.get('adjust')
        self.mirror=Mirror(load()).to(device)

    def bind(self,ref,frame):
        mirrored=self.mirror('reference',ref)
        x=torch.stack([features(ref),features(mirrored)])
        distances=(x[:,None]-self.centers).square().sum(-1).min(1).values
        static=(x[:,None]-self.fixed).square().sum(-1).min()
        self.flip=bool(distances[1]<distances[0])
        self.mix=float(distances.min()<static)
        if not self.mix:
            self.flip=False
            return self.net.base.bind(ref,frame)
        f=mirrored if self.flip else ref
        phi=basis(x[int(self.flip)],self.centers)
        v=phi@self.weights
        if self.adjust is not None:
            correction=torch.linalg.solve(basis(self.centers,self.centers),self.adjust[int(self.flip)])
            v[:32]+=phi@correction
        v=v.float().to(self.device)
        p=v[:32].view(1,-1)
        torch.nn.utils.vector_to_parameters(v[32:],self.net.feedback.parameters())
        def act(s,r):
            if self.flip:
                s=self.mirror('state',s)
                r=self.mirror('reference',r)
            future=f[(frame+1+self.net.base.lookahead).clamp_max(len(f)-1)]
            a=action(self.net,s,r,future,p)
            return self.mirror('action',a) if self.flip else a
        return act
