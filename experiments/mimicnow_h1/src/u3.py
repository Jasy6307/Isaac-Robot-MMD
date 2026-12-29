"""Shared timing feedback for sustained stance and alternating knee lifts."""
from .u2 import U2
from .support import action
import torch

def timing_action(net,s,r,future,p):
    a=action(net,s,r,future,p)
    if p.shape[-1]==40:
        # Full right knee lift in canonical coordinates. Fade before foot strike.
        gate=((r[:,39]-r[:,26]-.48)*4).clamp(0,1)
        dx=s[:,0]-r[:,0]
        dy=s[:,1]-r[:,1]-.013
        a[:,9]+=gate*(p[:,32]*dx+p[:,33]*s[:,7]+p[:,34]+p[:,35]*s[:,5])
        a[:,10]+=gate*(p[:,36]*dy+p[:,37]*s[:,8]+p[:,38]+p[:,39]*s[:,4])
    return a

class U3(U2):
    def __init__(self,path,device):
        super().__init__(path,device)
        self.timing=torch.load(path,weights_only=True,map_location='cpu')['timing']

    def bind(self,ref,frame):
        prior=super().bind(ref,frame)
        if not self.mix or ref[-1,[0,1,6]].abs().max()>.01:
            return prior
        swing=ref[:,39]-ref[:,26]
        active=swing.abs()>.35
        if active.sum()<55:
            return prior
        kind='knee' if swing.abs().max()>1. else 'hold'
        self.flip=bool(swing[active][0]<0)
        f=self.mirror('reference',ref) if self.flip else ref
        side=kind+str(int(self.flip))
        params,feedback=self.timing[side if side in self.timing else kind]
        p=params.to(self.device).view(1,-1)
        torch.nn.utils.vector_to_parameters(feedback.float().to(self.device),self.net.feedback.parameters())
        def act(s,r):
            if self.flip:
                s=self.mirror('state',s)
                r=self.mirror('reference',r)
            future=f[(frame+1+self.net.base.lookahead).clamp_max(len(f)-1)]
            a=timing_action(self.net,s,r,future,p)
            return self.mirror('action',a) if self.flip else a
        return act
