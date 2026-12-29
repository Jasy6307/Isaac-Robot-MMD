"""Observation-only and actuator-only probes. Nothing written to the frozen controller."""
import torch
from src.u41 import NA,obs
from src.u43 import prepare
from balance43_probe import BLOCKS

TWIST=[15,28]
WRIST=[16,17,29,30]
HAND=TWIST+WRIST
UP=BLOCKS['U']
MASKS=dict(twist=TWIST,wrist=WRIST,distal=HAND,proximal=[i for i in UP if i not in HAND],
           fullUpper=UP,distalPos=HAND,distalRate=HAND,distalErr=HAND,twistPos=TWIST,twistRate=TWIST,twistErr=TWIST,twistRef=TWIST,twistLeftRef=[15],twistRightRef=[28],
           clipped=TWIST,twistTilt=TWIST,
           armPos=UP,armRate=UP,armErr=UP,tilt=[],native=[],both=HAND)
PROBES=['native','twist','twistRate','twistErr','twistRef','twistLeftRef','twistRightRef','clipped','twistTilt','wrist','distal','distalPos','distalRate','distalErr','twistPos',
        'proximal','fullUpper','armPos','armRate','armErr','tilt','both']
STOP=dict(noKnee=[8,21],noHipPitch=[7,20],noHipRoll=[6,19],noHipYaw=[5,18],
          noLeftKnee=[8],noRightKnee=[21],noKneePitch=[8,21,9,22])

def relative_tilt(s,row):
    w,x,y,z=s[:,3:7].unbind(-1)
    R=torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                   2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                   2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).reshape(-1,3,3)
    rel=row[:,3:12].reshape(-1,3,3).transpose(1,2)@R
    return torch.stack([rel[:,2,1],rel[:,2,0],rel[:,1,0],1.-rel[:,0,0]],1)

def intervene(x,case,s,row):
    y=x.clone()
    ids=MASKS[case]
    # Layout in u41.obs: 13 root, 31 joint errors, 31 velocity errors, 15 previous
    # residuals, current 31 reference angles and 31 scaled velocities, preview features.
    assert NA==15 and torch.equal(x[:,90:121],row[:,18:49].clamp(-5,5))
    if not case.endswith(('Rate','Err')):
        y[:,[90+i for i in ids]]=0
    if not case.endswith(('Pos','Err')):
        y[:,[121+i for i in ids]]=0
    if not case.endswith(('Pos','Rate','Ref')) and case not in ('clipped','twistTilt'):
        y[:,[13+i for i in ids]+[44+i for i in ids]]=0
    if case=='clipped':
        # Keep the measured error channels. Clip only absolute targets outside a
        # symmetric 1 degree and 0.5 rad/s envelope for the reference forearm twist.
        a=[90+i for i in ids]
        b=[121+i for i in ids]
        y[:,a]=x[:,a].clamp(-torch.pi/180,torch.pi/180)
        y[:,b]=x[:,b].clamp(-.5*.14,.5*.14)
    if case in ('tilt','both','twistTilt'):
        y[:,9:13]=(relative_tilt(s,row)*4).clamp(-5,5)
    return y

def bind(model,ref,frame,case):
    features=torch.as_tensor(prepare(ref.cpu().numpy())[0],device=ref.device)
    prev=ref.new_zeros(len(frame),NA)
    @torch.no_grad()
    def act(s,r):
        row=features[frame]
        x=intervene(obs(s,row,prev),case,s,row)
        q,u=model.command(model(x),prev,r)
        prev.copy_(u)
        return q
    return act
