"""U443: add observable BVH rotations, settle mid-stride cuts, then reproject contacts.
No simulator, policy or evaluation files are inputs. Never replace prior releases.
"""
from prep443 import U,LIB,Path,sample,read,digest,save,batch,np,sys
from ground43 import (pose,norm,unit,smooth,zrot,links,limits,speeds,rig,J,Rotation,
    contacts,support_target,rising,project,geometry,validate,convert,torch,audit)

def orientation(x,d,mode):
    from orient443 import extract
    o=extract(d['row'])
    i=d['start'];s=slice(i,i+len(x))
    tilt_raw=o['tilt'][s];twist_raw=o['twist'][s]
    vt=o['tilt_valid'][s];vw=o['twist_valid'][s]
    assert len(vt)==len(x)
    # Bound at model ranges. A conservative pelvis target avoids clipping the waist.
    tilt=smooth(np.where(vt[:,None],tilt_raw,0.),1.4)
    tilt=np.clip(tilt,[-.26,-.33],[.26,.33])
    add=Rotation.from_euler('XY',tilt).as_matrix()
    old=x[:,3:12].reshape(-1,3,3).copy()
    x[:,3:12]=(old@add).reshape(-1,9)
    for start in (0,5,18):
        sign=np.array([1.,-1.,1.])
        a=x[:,18+start:21+start]
        prev=Rotation.from_euler('ZXY',a*sign).as_matrix()
        a[:]=Rotation.from_matrix(add.transpose(0,2,1)@prev).as_euler('ZXY')*sign
    twist=smooth(np.where(vw,twist_raw,0.),1.25)
    x[:,[33,46]]=twist
    a=x[:,18:49];a[:]=np.clip(a,*limits.T)
    for seq in (a,a[::-1]):
        for j in range(1,len(a)):seq[j]=seq[j-1]+np.clip(seq[j]-seq[j-1],-speeds*.98/30,speeds*.98/30)
    return dict(source_tilt=tilt_raw,source_twist=twist_raw,tilt_valid=vt,twist_valid=vw),o['info']

def tail(x,p0,c,target,flight,h,arm,mode):
    # Explicit appended braking steps, never counted as mocap. Two alternating
    # footprints for normal pace, one more for running. Keep source samples.
    v=(p0[-1,:2]-p0[-5,:2])*7.5
    speed=norm(v)
    if speed<.52:return x,p0,c,target,flight,h,arm
    side=x[-1,3:12].reshape(3,3)[:2,1]
    front=x[-1,3:12].reshape(3,3)[:2,0]
    v=v/max(1.,speed/3.5)
    m=3 if speed>2.15 else 2
    step=7 if speed>1.15 else 9
    duration=m*step+6
    u=np.arange(1,duration+1)
    t=np.minimum(u/(duration-3),1.)
    poseweight=rising(t)
    end=np.tile(x[-1],(duration,1))
    neutral=np.array([0.,0.,-.30,.60,-.30,0.]*2)
    end[:,J+18]+=(neutral-end[:,J+18])*poseweight[:,None]
    root=np.tile(p0[-1],(duration,1))
    root[:,:2]+=(t-.5*t*t)[:,None]*v*(duration-3)/30
    root[:,2]+=(.86-root[:,2])*poseweight
    end[:,:3]=root
    ext=np.tile(target[-1],(duration,1,1,1))
    stance=np.ones((duration,2),bool)
    # Last swing continues to land; otherwise move the trailing foot first.
    if c[-1].sum()==1:first=int(np.argmin(c[-1]))
    else:first=int(np.argmin(target[-1,:,:,:2].mean(1)@v))
    for j in range(m):
        a=j*step;b=a+step;f=(first+j)%2
        origin=ext[a,f].copy()
        dest=origin.copy()
        center=root[min(duration-1,b+4),:2]+side*(.115 if not f else -.115)+.028*front
        dest[:,:2]+=center-dest[:,:2].mean(0)
        dest[:,2]=0.
        frac=np.clip((u-a)/step,0.,1.)
        w=rising(frac)
        ext[a:,f]=origin+(dest-origin)*w[a:,None,None]
        ext[a:,f,:,2]+=.062*np.sin(np.pi*frac[a:,None])
        stance[a:b-1,f]=False
    ext[:,1-first,:,2]=np.where(stance[:,1-first,None],0.,ext[:,1-first,:,2])
    return (np.vstack([x,end]),np.vstack([p0,root]),np.vstack([c,stance]),np.vstack([target,ext]),
            np.r_[flight,np.zeros(duration,bool)],np.vstack([h,ext[...,2].min(2)]),
            np.concatenate([arm,np.repeat(arm[-1:],duration,axis=0)]))

def build(k,d,mode):
    p,h0=sample(d)
    p=smooth(p,1.2)
    n=len(p)
    scale=.794/np.median(norm(p[:,[3,10]]-p[:,[4,11]])+norm(p[:,[4,11]]-p[:,[5,12]]))
    h=h0*scale
    lat=p[:,3]-p[:,10]
    yaw=smooth(np.unwrap(np.arctan2(-lat[:,0],lat[:,1])),1)
    p=(p-p[0,0]*[1.,1.,0.])@zrot(yaw[0])*scale
    p0=p[:,0].copy()
    p0[:,2]+=.0494+.08705-(p[:,[5,12],2]-smooth(np.maximum(h-.008,0),.65)).min(1)
    p0[:,2]=smooth(p0[:,2],1.3)
    arm=unit(p[:,[8,15]]-p[:,[7,14]])*.215+unit(p[:,[9,16]]-p[:,[8,15]])*.205
    if 'old' in d and not d['corrected']:
        path=Path(d['old'])
        assert digest(path)==d['old_hash']
    else:
        path=U/'seed'/(k+'.npz')
        assert digest(path)==read(path.with_suffix('.json'))['ref_hash']
    with np.load(path) as f:
        x=f['x'][:-60].astype(float)
        c,clean,drift,flight,spd=contacts(p,h,True)
        if k=='E05':
            c=f['planned_stance'].copy();clean=f['adjusted_heights'].copy();flight[:]=False
    assert len(x)==n
    target,desired=support_target(p,x,clean,c,flight,toe=k=='E06')
    expected=clean if np.quantile(drift,.90)>.018 else h
    if k=='E05':
        target=geometry(x)[2];expected=target[...,2].min(2)
    labels,info=orientation(x,d,mode)
    extend=tail
    if mode>=6:
        from stop443 import settle
        extend=settle
    x,p0,c,target,flight,expected,arm=extend(x,p0,c,target,flight,expected,arm,mode)
    settings=dict(robust=True,moment=1.7,cycles=14,lock_xy=175.,tol=np.array([.034,.055,.071]),
                  enhance=115,polish=6,step_scale=.67,vel_weight=.40)
    if mode or k in ('H03','H08','A17','E05'):
        settings.update(cycles=23,polish=12,moment=2.,lock_xy=185.,enhance=135,
                        gap_weight=25.,pair_weight=35.,foot_gap=.009,waist_limits=True)
    if mode==2:settings.update(cycles=29,polish=15,moment=3.,lock_xy=115.,enhance=75.,pair_weight=65.,gap_weight=40.,tol=np.array([.048,.042,.070]))
    if k=='E05':settings.update(replan=True,cycles=31)
    if mode>=3:
        from refine443 import refine
        x=refine(k,x,p0,c,target,flight,arm,n,mode,settings)
    else:
        x=project(x,p0,c,target,flight,**settings)
    # Pass a true world angular velocity, including pelvis roll and pitch.
    x[:,2]+=np.where(flight,target[...,2].min((1,2)),0.)-geometry(x)[2][...,2].min((1,2))
    R=x[:,3:12].reshape(-1,3,3)
    x[:,12:15]=np.gradient(x[:,:3],axis=0)*30
    x[:,49:]=np.gradient(x[:,18:49],axis=0)*30
    w=Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).as_rotvec()*30
    x[:-1,15:18]=(w+np.vstack([w[0],w[:-1]]))*.5
    x[-1,12:18]=0.;x[-1,49:]=0.
    full=np.vstack([x,np.tile(x[-1],(60,1))]).astype('f')
    contact,q=validate(full)
    assert q['sole_min_m']>=-1e-5
    P,R=pose(full)
    xyz=convert(torch.tensor(P),inverse=True).numpy()
    quat=Rotation.from_matrix(convert(torch.tensor(R),'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*xyz.shape[:2],4)
    wrist=P[:-60,links('wrist_deviation')]-P[:-60,links('shoulder_yaw')]
    q.update(scale=float(scale),wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist-arm)**2))*100),
        root_shift_cm=float(norm(full[:-60,:3]-p0).max()*100),speed_ratio=q['velocity_fraction'])
    from src.u4_ik import fk
    arr=dict(x=full,contact=contact,bones=P,poses=np.concatenate([xyz,quat],axis=-1),names=fk.names,
             original_heights=h,heights=expected,adjusted_heights=target[...,2].min(2),planned_stance=c,
             flight=flight,floor_drift=drift,**labels)
    audit(arr,q)
    sole=arr['sole'];low=sole[...,2].min(2)
    slip=norm(np.diff(sole[...,:2],axis=0))*30
    mask=(sole[1:,:,:,2]<.01)&(sole[:-1,:,:,2]<.01)
    q.update(native_id=float(arr['id_ok'][:n-2].mean()),native_rms_cm=float(np.sqrt(np.mean((low[:n]-expected[:n])**2))*100),
        raw_rms_cm=float(np.sqrt(np.mean((low[:n]-h)**2))*100),
        near_p95_mps=float(np.quantile(slip[mask],.95)),end_mps=float(norm(np.diff(x[:,:2],axis=0)[-1])*30),
        planned_flight=int(flight.sum()),false_air=int(np.sum((low.min(1)>.002)&~flight)),
        tilt_deg=float(np.degrees(np.arccos(np.clip(x[:,11],-1,1))).max()),
        twist_deg=float(np.degrees(np.abs(x[:,[33,46]]).max())),native_steps=n-1,tail_steps=len(x)-n)
    if q['tail_steps']:
        if q['native_id']<.8:q['warnings'].append('原段动力学')
        if q['native_rms_cm']>2:q['warnings'].append('原段足高')
    if q['end_mps']>.55:q['warnings'].append('收尾')
    if q['false_air']:q['warnings'].append('非计划离地')
    return arr,dict(qa=q,mode=mode,orientation=info,steps=len(x)-1,source=d['row']['SHA256'],seed_hash=digest(path))

def run(job):
    k,d,mode,folder=job
    base=U/folder/(k+'.npz')
    if base.with_suffix('.json').exists():
        assert read(base.with_suffix('.json'))['ref_hash']==digest(base)
        return k,'cached'
    arr,m=build(k,d,mode)
    with base.open('xb') as f:np.savez(f,**arr)
    m['ref_hash']=digest(base)
    save(base.with_suffix('.json'),m)
    q=m['qa']
    return k,'/'.join(q['warnings']) or 'ok',' '.join(f'{q[a]:.3f}' for a in ('slip_mps','id_feasible','max_depth_mm','sole_rms_cm','end_mps','tilt_deg','twist_deg'))
if __name__=='__main__':
    folder,mode,n,*ids=sys.argv[1:]
    data=read(U/'sources.json')
    assert folder.isidentifier()
    (U/folder).mkdir(exist_ok=True)
    keys=[]
    for i in ids:
        if i in data:keys.append(i)
        elif i=='pilot':keys.extend(k for k,d in data.items() if d['pilot'])
        elif i=='legacy':keys.extend(k for k,d in data.items() if 'old' in d)
        elif i=='all':keys.extend(data)
        elif i=='fresh':keys.extend(k for k in data if k[0] in 'NX')
        else:raise ValueError(i)
    batch(run,[(k,data[k],int(mode),folder) for k in dict.fromkeys(keys)],int(n))
