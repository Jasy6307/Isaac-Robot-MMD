"""Second projection for failed samples, no policy feedback or changes to legacy thresholds."""
from ground43 import np,torch,links,project,limits,speeds,smooth,geometry,unit,norm
from src.u4_ik import fk,tensor
def armfit(x,arm):
    # Adjust shoulder and elbow only. BVH axial signal remains a target.
    idx=np.r_[11:15,24:28]
    theta=tensor(x[:,18:49].copy())
    pos=tensor(x[:,:3])
    rot=tensor(x[:,3:12].reshape(-1,3,3))
    base=theta[:,idx]
    u=base.clone().requires_grad_()
    lo,hi=tensor(limits[idx].T)
    opt=torch.optim.LBFGS([u],max_iter=52,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        q=theta.clone()
        q[:,idx]=u
        p=fk(pos,rot,pos,pos,q,q)[0]
        w=p[:,links('wrist_deviation')]-p[:,links('shoulder_yaw')]
        loss=(w-tensor(arm)).square().sum()+.003*(u-base).square().sum()
        loss+=.03*u.diff(n=2,dim=0).square().sum()+25*(u-u.clamp(lo,hi)).square().sum()
        loss+=3*(u.diff(dim=0).abs()-tensor(speeds[idx])*.97/30).relu().square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    q=u.detach().numpy().clip(*limits[idx].T)
    for seq in (q,q[::-1]):
        for i in range(1,len(q)):seq[i]=seq[i-1]+np.clip(seq[i]-seq[i-1],-speeds[idx]*.985/30,speeds[idx]*.985/30)
    x[:,idx+18]=q

def refine(k,x,p0,c,target,flight,arm,n,mode,settings):
    if k=='C11' or mode>=4:armfit(x,arm)
    # Reserve lateral separation of the two sole boxes. Horizontal lateral
    # axis prevents a tilted pelvis from collapsing projection at large dz.
    left=unit(np.column_stack([-x[:,6],x[:,3],np.zeros(len(x))]))
    lateral=(target*left[:,None,None]).sum(-1)
    overlap=(.024-lateral[:,0].min(-1)+lateral[:,1].max(-1)).clip(0.,.16)
    target+=smooth(overlap,1.35)[:,None,None,None]*left[:,None,None,:]*np.array([.5,-.5])[None,:,None,None]
    # Force the last finite difference to settle; the final 60 held samples
    # remain out of the IK and inverse-dynamics denominators.
    if not flight[-1] and mode!=4:
        x[-1]=x[-2]
        settings.update(hold_tail=True)
    settings.update(cycles=22,polish=11,lock_xy=130.,moment=2.2,pair_weight=52.,gap_weight=96.,foot_gap=.020,
                    waist_limits=True,step_scale=.65,tol=np.array([.038,.044,.069]))
    if len(x)>n:
        # A fast trailing leg needs a larger knee excursion to clear the floor.
        # Seed swing flexion and put the foot under the future landing.
        from src.u4_ik import feet
        for f,i in enumerate((23,36)):
            for t in range(n,len(x)):
                motion=x[t,3:12].reshape(3,3).T@(target[t,f].mean(0)-p0[t])
                knee=np.clip(.60+max(0.,motion[2]+.84)*4,.45,1.55)
                bend=np.arctan2(motion[0]-.04,.75)
                roll=np.arctan2(motion[1]-(.09 if not f else -.09),.75)
                x[t,i:i+6]=[0,-roll,-knee*.5-bend,knee,-knee*.5+bend,roll]
        x[-1]=x[-2]
        settings.update(cycles=29,polish=15,lock_xy=114.,step_scale=.65,vel_weight=.6,replan=True)
    if mode==4:settings.update(moment=1.4,foot_gap=.012,gap_weight=58.,lock_xy=198.,enhance=70,polish=15)
    if mode==5:settings.update(moment=3.8,foot_gap=.032,gap_weight=140.,lock_xy=110.,enhance=195,polish=19)
    if mode>=7:
        settings.update(clearance_pairs=('left_hip_pitch/right_hip_pitch',),
                        pair_weight=125.,gap_weight=105.,foot_gap=.022,polish=18)
    return project(x,p0,c,target,flight,**settings)
