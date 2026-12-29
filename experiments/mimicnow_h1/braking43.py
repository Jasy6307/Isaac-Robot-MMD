"""Explore a landing-step teaching signal for clips cut in mid-run.
Does not modify the reference bank, PD controls, inference or acceptance thresholds.
"""
from project43 import project,np,geometry,root,read,write,validate,pose,cols,J,digest,norm,unit,zrot,limits,speeds,collisions
from src.landing43 import landing_hint
from src.u4_check import dynamics
from src.u41 import Actor,IDX
import sys

def ease(x):
    a=np.clip(x,0.,1.)
    return (3.-2.*a)*a*a

def solve_hint(x,alpha=.05,late=0,limit=.08,two=True):
    n=len(x)-61
    start=max(n-36,0)
    end=n+12
    original=x[start:end+1].astype(float)
    _,_,feet,com=geometry(original)
    hint=landing_hint(x,geometry(x)[2])
    if hint[4]<=0:return None
    t=np.arange(start,end+1)-n
    u=hint[2:4]
    f=np.argmax(np.where(feet[-1,:,:,2].min(1)<.012,feet[-1,:,:,:2].mean(1)@u,-100.))
    target=feet.copy()
    contact=feet[...,2].min(2)<.007
    point=original[-1,:2]+alpha*u
    side=np.array([-u[1],u[0]])
    point+=side*(.05 if f==0 else -.05)
    # Preserve the original placement of the stance preceding the last swing.
    # The incoming support should land close to the centre of mass.
    old=feet[-1,f,:,:2].mean(0)
    d=point-old
    a=np.flatnonzero(~contact[:,f]&(t<=0))[-1]
    b=a
    while b>1 and not contact[b-1,f]:b-=1
    land=a+1+late
    ramp=ease((np.arange(len(t))-b+1)/(land-b+1))
    base=feet[-1,f]-feet[-1,f].mean(0)
    flat=base.copy()
    flat[:,:2]=np.outer(np.array([-.5,-.5,.5,.5])*norm(base[2]-base[0]),u)+np.outer(np.array([-.5,.5,-.5,.5])*norm(base[1]-base[0]),side)
    flat[:,2]=0.
    shape=feet[:,f]-feet[:,f].mean(1,keepdims=True)
    adj=ramp[:,None,None]*(flat[None]-shape)
    target[:,f]+=adj
    target[:,f,:,:2]+=ramp[:,None,None]*d
    target[:,f,:,2]-=target[:,f,:,2].min(1,keepdims=True)
    target[b:land,f,:,2]+=(.08*np.sin(np.pi*ramp[b:land]))[:,None]
    contact[b:land,f]=False
    contact[land:,f]=True
    contact[a:land,1-f]=True
    target[a:land,1-f,:,2]-=target[a:land,1-f,:,2].min(1,keepdims=True)
    # Settle the braking foot and moderately decelerate the original pelvis path.
    p0=original[:,:3].copy()
    q=np.maximum(-t,0)
    p0[:,:2]+=np.where((q<15)[:,None],(.08*np.sin(np.pi*q/15))[:,None]*u,0)
    p0[t>=0]=original[-1,:3]
    prior=original.copy()
    prior[:,18+J[f*6+2]]-=ramp*.72
    prior[:,18+J[f*6]]*=1.-ramp
    prior[:,18+J[f*6+1]]*=1.-ramp
    prior[:,18+J[f*6+3]]+=ramp*.17
    prior[:,18+J[f*6+4]]+=ramp*.44
    if two:
        # Lower the trailing shoe into a second support, behind the leading foot.
        j=1-f
        tau=ease((t+9)/11)
        dst=original[-1,:2]-.125*u+side*(.085 if j==0 else -.085)
        target[:,j]=feet[:,j]*(1.-tau[:,None,None])+tau[:,None,None]*(flat+np.r_[dst,0])
        target[:,j,:,2]-=target[:,j,:,2].min(1,keepdims=True)*tau[:,None]
        target[:,j,:,2]+=.025*np.sin(np.pi*tau)[:,None]
        contact[(t>=-7)&(t<2),j]=False
        contact[t>=2,j]=True
        target[...,2]-=np.where(contact,target[...,2].min(2),0.)[:,:,None]
        w=ease((t+10)/12)
        for leg in (0,1):
            idx=18+J[leg*6:leg*6+6]
            goal=np.array([0.,0.,-.56 if leg==f else -.18,.77,-.28 if leg==f else -.51,0.])
            prior[:,idx]=(1.-w[:,None])*prior[:,idx]+w[:,None]*goal
    out=project(prior,p0,contact,target,~contact.any(1),replan=True,robust=True,cycles=38,moment=2.,
                enhance=140,lock_xy=125.,step_scale=.62,tol=np.array([limit,limit,.062]),vel_weight=.55,polish=11)
    out[:,2]-=geometry(out)[2][...,2].min((1,2))
    out[:,49:]=np.gradient(out[:,18:49],axis=0)*30.
    out[:,12:15]=np.gradient(out[:,:3],axis=0)*30.
    out[-1,49:]=0.
    out[-1,12:15]=0.
    p,R=pose(out)
    _,_,sole,com=geometry(out)
    v=dynamics(p,R,sole)
    depth,hits,count=collisions(p,R)
    actor=Actor(283)
    def desire(x):return x[:,18:49]+x[:,49:]*actor.lead.numpy()
    actions=(desire(out)-desire(original))[:,IDX]/actor.amp.numpy()
    active=(t>=-19)&(t<=4)
    from scipy.spatial import ConvexHull
    last=sole[-1]
    eq=ConvexHull(last[last[...,2].min(1)<.01,:,:2].reshape(-1,2)).equations
    risk=float((eq[:,:2]@com[-1,:2]+eq[:,2]).max())
    meta=dict(risk=risk,steps=[start,end],leg=int(f),feasible=float(v[active[1:-1]].mean()),
              worst_dq_deg=float(np.rad2deg(abs(out[active,18:49]-original[active,18:49])).max()),
              control_max=float(abs(actions[active]).max()),shift=float(norm(out[active,:2]-original[active,:2]).max()),
              collision=float(depth.max()),foot=sole[-1,f].mean(0).tolist(),
              stable=float(norm(sole[-1,f,:,:2].mean(0)-com[-1,:2])))
    return dict(x=out,guide=actions,t=t,sole=sole,com=com),meta

if __name__=='__main__':
    folder=root/sys.argv[1]
    folder.mkdir(exist_ok=False)
    from concurrent.futures import ProcessPoolExecutor
    keys={}
    for sub in ('U43dev','U43extra'):
        for k,m in read(root/sub/'manifest.json').items():
            f=root/sub/(k+'.npz')
            assert digest(f)==m['ref_hash']
            with np.load(f) as a:x,sole=a['x'],a['sole']
            if landing_hint(x,sole)[4]==0:continue
            seq=[(delta,late,lim) for delta in (-.075,-.02,.025,.08) for late in (0,1) for lim in (.055,.085,.105)]
            if len(sys.argv)>2 and sys.argv[2]=='refine':
                seq=[(d,1,tol) for d in (.005,.04,.07,.11) for tol in (.060,.065,.067,.070,.073,.078)]
            with ProcessPoolExecutor(max_workers=4) as pool:
                tasks=[pool.submit(solve_hint,x,*args) for args in seq]
                for i,task in enumerate(tasks):
                    y,q=task.result()
                    q['args']=seq[i]
                    print(k,i,q,flush=True)
                    np.savez(folder/(k+'_'+str(i)+'.npz'),**y)
                    keys[k+'_'+str(i)]=q
    write(folder/'candidates.json',keys)
