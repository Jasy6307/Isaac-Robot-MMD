"""Guarded U4.3 inference. The U4.3 checkpoint and the production actor stay unchanged."""
import math
import torch
from .u41 import NA, IDX, obs
from .u43 import U43, prepare

TWIST=(15,28)
UPPER=tuple(j for j in range(31) if j not in IDX)
THRESHOLD=math.radians(1.)

def guard(ref, joints=UPPER):
    """Bound to one complete reference, not a live future data stream.
    A single decision at bind time prevents chattering close to the threshold.
    """
    if ref.ndim!=2 or ref.shape[1]!=80 or not torch.isfinite(ref).all():
        raise ValueError('Expected a finite [frames,80] reference')
    if tuple(joints) not in (TWIST,UPPER):
        raise ValueError('Only the two audited observation masks are supported')
    return bool(ref[:,[18+i for i in TWIST]].abs().amax()>THRESHOLD)

class Native:
    active=False
    debug=None
    def __init__(self,actor):
        self.actor=actor
    def __call__(self,s,r):
        return self.actor(s,r)
    def observe(self,contact):
        pass

class Guarded:
    """Hide unreliable joint channels from the waist/leg network only."""
    active=True
    debug=None
    def __init__(self,model,ref,frame,joints):
        self.frame=frame
        self.model=model
        table,sole,_=prepare(ref.detach().cpu().numpy())
        self.table=torch.as_tensor(table,device=ref.device)
        self.sole=ref.new_tensor(sole)
        self.prev=ref.new_zeros(len(frame),NA)
        # Joint and velocity errors followed by absolute joint and velocity inputs.
        assert NA==15 and torch.equal(self.table[:,155:186],ref[:,18:49])
        self.index=torch.tensor([start+j for start in (13,44,90,121) for j in joints],device=ref.device)
    @torch.no_grad()
    def __call__(self,s,r):
        x=obs(s,self.table[self.frame],self.prev)
        x.index_fill_(1,self.index,0.)
        cmd,u=self.model.command(self.model(x),self.prev,r)
        self.prev.copy_(u)
        return cmd
    def observe(self,contact):
        pass

class U431(U43):
    """Wide guard is the default. narrow=True is the forearm-only ablation."""
    def __init__(self,path,device,*,narrow=False):
        super().__init__(path,device)
        self.joints=TWIST if narrow else UPPER
    def bind(self,ref,frame):
        if not guard(ref,self.joints):
            return Native(super().bind(ref,frame))
        return Guarded(self.actor,ref,frame,self.joints)

class U432(U431):
    """Add measured load/COM feedback on guarded motions; step observe() after physics."""
    def bind(self,ref,frame):
        base=super().bind(ref,frame)
        if not base.active:
            return base
        from .balance432 import Balance
        return Balance(base,ref,frame)
