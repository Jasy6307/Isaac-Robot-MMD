"""Causal guarded balance feedback for U4.3.2. All distances in metres, angles in rad."""
import torch
from .kinematics import Kinematics
from .robot import load

# Ankle pitch / roll gain (rad/m), knee transfer (rad/share), step placement (rad/m).
DEFAULT=(.60,.30,.027,.25)
DEBUG=('left_N','right_N','com_x','com_y','vx','vy','capture_x','capture_y',
       'desired_left','actual_left','miss_left','miss_right','slip_left','slip_right',
       'ankle_pitch_left','ankle_pitch_right','ankle_roll_left','ankle_roll_right',
       'knee_left','knee_right','swing_pitch_left','swing_pitch_right')

def matrix(q):
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(-1,3,3)

class Mechanics:
    def __init__(self,device):
        rig=load()
        self.fk=Kinematics(rig).to(device=device,dtype=torch.float64)
        bodies=[rig['bodies'][n] for n in self.fk.names]
        self.local=torch.tensor([b['com'] for b in bodies],dtype=torch.float64,device=device)
        self.mass=torch.tensor([b['mass'] for b in bodies],dtype=torch.float64,device=device)
        self.share=(self.mass/self.mass.sum())[None,:,None]
        self.feet=[self.fk.names.index(n+'_ankle_roll') for n in ['left','right']]
        c=rig['bodies']['left_ankle_roll']['colliders'][0]['points_h1']
        self.mid=torch.tensor([.5*(c['heel'][0]+c['toe'][0]),0,c['heel'][2]],device=device,dtype=torch.float64)

    def body(self,s):
        state=s.double()
        p,R,v,w=self.fk(state[:,:3],matrix(state[:,3:7]),state[:,7:10],state[:,10:13],
                        state[:,13:44],state[:,44:])
        d=(R@self.local[...,None])[...,0]
        com=((p+d)*self.share).sum(1)
        speed=((v+torch.linalg.cross(w,d))*self.share).sum(1)
        rf=R[:,self.feet]
        d=rf@self.mid
        sole=p[:,self.feet]+d
        vs=v[:,self.feet]+torch.linalg.cross(w[:,self.feet],d)
        return tuple(a.to(s) for a in (com,speed,sole,vs,rf))

    def plan(self,table,sole):
        # Each sample uses COM, its velocity, and the support change of the NEXT goal.
        c,v,feet,_,_=self.body(table[:,80:155])
        grounded=(sole[...,2].amin(-1)<.005)
        # Low-pass the reference acceleration for the ZMP projection. Never use
        # the measured future. A bilateral target includes both admissible feet.
        dv=torch.gradient(v[:,:2],dim=0)[0]*30.
        acc=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(dv.T[None],(2,2),mode='replicate'),5,1)[0].T
        zmp=c[:,:2]-acc*c[:,2:3]/9.81
        baseline=feet[:,0,:2]-feet[:,1,:2]
        share=((zmp-feet[:,1,:2])*baseline).sum(-1)/baseline.square().sum(-1).clamp_min(.003)
        share=torch.where(grounded.all(1),share.clamp(.12,.88),grounded[:,0].float())
        return torch.cat((c,v,grounded.float(),share[:,None],table[:,3:12]),dim=1)

class Feedback:
    """One state per environment. Contact rows summarize the previous four substeps."""
    def __init__(self,mechanics,gains):
        self.m=mechanics
        self.gains=gains
        self.force=gains.new_zeros(len(gains),2)
        self.count=torch.zeros_like(self.force)
        self.ready=False
        self.debug=None

    def observe(self,force):
        if self.ready:
            raise RuntimeError('Duplicate load sample')
        self.force=force.clamp_min(0.)
        self.ready=True

    def update(self,state,plan,nxt,cmd):
        c,v,feet,vs,rf=self.m.body(state)
        gain_x,gain_y,gain_k,gain_s=self.gains.unbind(1)
        curr=plan[:,6:8]>.5
        want=nxt[:,6:8]>.5
        stance=want & curr
        flight=~curr.any(1)|~want.any(1)
        f=self.force
        load=f/f.sum(1,keepdim=True).clamp_min(1.)
        measured=(f.sum(1)>5)&self.ready
        self.ready=False
        self.count=torch.where(curr & (f<=5) & measured[:,None],self.count+1.,0.)
        # The support polygon alone is unreliable at a jump or a step.
        # Use displacement from the planned divergent component of motion.
        tau=torch.sqrt(plan[:,2:3].clamp(.50,1.25)/9.81)
        dc=c[:,:2]-plan[:,:2]
        dv=v[:,:2]-plan[:,3:5]
        capture=dc+tau*dv
        R=plan[:,9:18].reshape(-1,3,3)
        local=(capture[:,None]@R[:,:2,:2]).squeeze(1)
        slip=vs[:,:,:2].norm(dim=-1)
        # Do not push off a swinging foot. A slipping sole has less authority.
        weight=stance.float()*measured[:,None]*(f/95.).clamp(0.,1.)
        weight=weight/(1.+.6*(slip-.12).clamp(0.,1.))
        forward=(rf[:,:,:2,0]*capture[:,None]).sum(-1)
        lateral=(rf[:,:,:2,1]*capture[:,None]).sum(-1)
        def dead(a):return a.sign()*(a.abs()-.003).clamp_min(0.)
        pitch=(gain_x[:,None]*dead(forward)).clamp(-.061,.061)*weight
        roll=(gain_y[:,None]*dead(lateral)).clamp(-.044,.044)*weight
        # Shift the pressure centre towards the divergent error. Only redistribute
        # sustained bilateral load; extend a persistently unloaded knee first.
        base=feet[:,0,:2]-feet[:,1,:2]
        share_shift=(capture*base).sum(-1)/base.square().sum(-1).clamp_min(.01)
        desired=(plan[:,8]+.55*share_shift).clamp(.06,.94)
        transfer=(desired-load[:,0]).clamp(-.65,.65)
        transfer*=stance.all(1)&measured
        extension=(self.count>=2).float()*stance*measured[:,None]
        knee=(-gain_k[:,None]*(torch.stack((transfer,-transfer),1)+.35*extension)).clamp(-.045,.045)
        # Steer a free foot toward a recovery placement. Never force it to the
        # ground; all outputs vanish at takeoff and throughout flight.
        swing=~want & ~curr & (f<=5) & measured[:,None] & ~flight[:,None]
        step=(-gain_s[:,None]*local[:,0:1]).clamp(-.07,.07)*swing
        side=(-gain_s[:,None]*local[:,1:2]).clamp(-.05,.05)*swing
        out=cmd.clone()
        out[:,[7,20]]+=step-.5*knee
        out[:,[6,19]]+=side
        out[:,[8,21]]+=knee
        out[:,[9,22]]+=pitch-.5*knee
        out[:,[10,23]]+=roll
        self.debug=torch.cat((f,c[:,:2],v[:,:2],capture,desired[:,None],load[:,:1],
                              self.count,slip,pitch,roll,knee,step),1)
        return out

class Balance:
    active=True
    def __init__(self,base,ref,frame):
        self.base=base
        self.frame=frame
        mechanics=Mechanics(ref.device)
        self.plan=mechanics.plan(base.table,base.sole)
        self.feedback=Feedback(mechanics,ref.new_tensor([DEFAULT]).expand(len(frame),-1))
        self.debug=None
        self.pending=False

    @torch.no_grad()
    def __call__(self,state,r):
        if self.pending:raise RuntimeError('Call actor.observe(contact) after each physics step')
        t=self.frame
        cmd=self.base(state,r)
        out=self.feedback.update(state,self.plan[t],self.plan[(t+1).clamp_max(len(self.plan)-1)],cmd)
        self.debug=self.feedback.debug
        self.pending=True
        return out

    @torch.no_grad()
    def observe(self,contact):
        if not self.pending or contact.shape!=(len(self.frame),4,2,3):
            raise ValueError('Expected four substep left/right 3D contact measurements')
        self.feedback.observe(contact[:,:,:,2].mean(1))
        self.pending=False
