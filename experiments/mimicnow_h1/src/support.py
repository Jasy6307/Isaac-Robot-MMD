"""Reference and measured-state feedback for the D2 mobility branch."""
import torch

# Lateral/sagittal capture error feedback, preview, PD lead, and swing compensation.
CENTER=[1.,.07,.05, 1.,.30,.9,.22, .0,.0, .0,.0, .0,.0, .0,.0, .0,.0, .0,.0, .0,.0, .0,.0, .0,.0, .0]
SIGMA=[.25,.08,.025, .6,.12,.5,.10, .65,.6, .24,.23, .06,.09, .05,.05, .04,.05, .045,.05, .025,.025, .08,.08, .02,.02, .15]
LANDING=[.035,.012,.0,.0,.0,.0]
LANDING_SIGMA=[.035,.028,.024,.024,.018,.018]

def action(net,s,r,future,p):
    # p can be broadcast down a batch, or one parameter vector per candidate.
    q=r[:,18:49]
    v=r[:,49:]
    a=q+v*p[:,2:3]
    a=a.clone()
    dx=s[:,0]-r[:,0]
    dy=s[:,1]-r[:,1]
    x=(dx+p[:,6]*s[:,7]-p[:,1]*r[:,12]).clamp(-.18,.18)
    y=(dy+p[:,4]*s[:,8]-p[:,1]*r[:,13]).clamp(-.18,.18)
    lat=r[:,1]+p[:,1]*r[:,13]
    roll=2*s[:,4]+.06*s[:,10]
    pitch=2*s[:,5]+.06*s[:,11]
    # For -X roll joints a positive ankle command accelerates the body towards -Y.
    side=((q[:,21]-q[:,8])*5).clamp(-1,1)
    for j,sign in ((6,1),(19,-1)):
        swing=(-sign*side).clamp_min(0)
        stance=(sign*side).clamp_min(0)
        a[:,j]+=lat*(p[:,0]-1)/.79+p[:,7]*y+p[:,9]*roll+p[:,11]*side+p[:,13]*sign*swing
        a[:,j+1]+=p[:,8]*x+p[:,10]*pitch+p[:,12]*stance+p[:,14]*swing
        a[:,j+2]+=p[:,15]*stance+p[:,16]*swing
        a[:,j+3]+=p[:,5]*x+p[:,17]*stance+p[:,18]*swing+p[:,23]
        a[:,j+4]+=p[:,3]*y+p[:,19]*side+p[:,20]*sign*swing+p[:,24]*lat*10
        if p.shape[1]>26:
            # Compensate inward drift of the swing foot during knee extension.
            lower=(-v[:,j+2]).clamp(0,1)*swing
            a[:,j]-=sign*(p[:,26]*swing+p[:,27]*lower)
            a[:,j+4]+=sign*p[:,28]*swing
            a[:,j+1]+=p[:,29]*lower
            a[:,j+2]+=p[:,30]*lower
            a[:,j+4]+=p[:,31]*(future[:,1]-r[:,1])*25
    a[:,1]+=p[:,21]*side
    a[:,2]+=p[:,22]*side.abs()
    # Frozen F1 upper body and model-trained feedback. Full precision in both paths.
    base=net.base(s,r,future)
    for l,u in ((0,1),(3,5),(11,18),(24,31)):
        a[:,l:u]=base[:,l:u]
    return a+.05*p[:,25:26]*net.feedback(torch.cat((s,r[:,18:]),-1))
