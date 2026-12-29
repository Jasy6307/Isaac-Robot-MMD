"""Explicit follow-through for CMU trials truncated while travelling. No extra static samples."""
from ground43 import np,norm,rising,zrot,Rotation,links,pose,J
def settle(x,p0,c,target,flight,h,arm,mode):
    v=(p0[-1,:2]-p0[-5,:2])*7.5
    speed=norm(v)
    if speed<.52:return x,p0,c,target,flight,h,arm
    # A moving pelvis needs several steps of recovery. The initial planted
    # foot is retained, arm swing settles and the torso returns upright.
    axis=x[-1,3:12].reshape(3,3)
    yaw=np.arctan2(axis[1,0],axis[0,0])
    R=zrot(np.array([yaw]))[0]
    side,front=R[:2,1],R[:2,0]
    v=v/max(1.,speed/3.7)
    m=(4 if speed>1.9 else 3) if mode==6 else (5 if speed>2.9 else 4)
    times=np.array(([6,8,9,11,12] if mode==6 else [7,8,10,11,13])[:m])
    if speed<1.5:times+=1
    n=int(times.sum())+6
    u=np.arange(1,n+1)
    t=np.minimum(u/(n-2),1.)
    w=rising(t)
    end=np.tile(x[-1],(n,1))
    q=end[:,18:49]
    q[:,0:5]*=(1.-.88*w[:,None])
    q[:,[11,13,24,26]]*=(1.-.70*w[:,None])
    omega=Rotation.from_matrix(R.T@axis).as_rotvec()
    end[:,3:12]=(R@Rotation.from_rotvec((1.-w[:,None])*omega).as_matrix()).reshape(n,9)
    root=np.tile(p0[-1],(n,1))
    root[:,:2]+=(t-t*t*.5)[:,None]*v*(n-2)/30
    root[:,2]=root[:,2]*(1-w)+.825*w
    end[:,:3]=root
    ext=np.tile(target[-1],(n,1,1,1))
    stance=np.ones((n,2),bool)
    if c[-1].sum()==1:first=int(np.argmin(c[-1]))
    else:first=int(np.argmin(target[-1,:,:,:2].mean(1)@v))
    for j,step in enumerate(times):
        a=int(times[:j].sum());b=a+step;f=(first+j)%2
        origin=ext[a,f].copy()
        dest=origin.copy()
        # Time of the foot's next unloading, with an offset ahead of CoM.
        dt=min(n-1,b+(5 if mode==6 else 6))
        center=root[dt,:2]+side*(.107 if not f else -.107)+.035*front
        if j<m-2:center+=.045*v
        dest[:,:2]+=center-dest[:,:2].mean(0)
        dest[:,2]=0.
        frac=np.clip((u-a)/step,0.,1.)
        s=rising(frac)
        ext[a:,f]=origin+(dest-origin)*s[a:,None,None]
        ext[a:,f,:,2]+=.054*np.sin(np.pi*frac[a:,None])
        stance[a:b-1,f]=False
    ext[:,1-first,:,2]=np.where(stance[:,1-first,None],0.,ext[:,1-first,:,2])
    pp=pose(end)[0]
    added_arm=pp[:,links('wrist_deviation')]-pp[:,links('shoulder_yaw')]
    return (np.vstack([x,end]),np.vstack([p0,root]),np.vstack([c,stance]),np.vstack([target,ext]),
            np.r_[flight,np.zeros(n,bool)],np.vstack([h,ext[...,2].min(2)]),np.concatenate([arm,added_arm]))
