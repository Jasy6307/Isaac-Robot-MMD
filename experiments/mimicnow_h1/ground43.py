"""U4.3. Infer ground from stance intervals; reproject FK, contact and whole-body wrench.
Uses the source time line, without any policy inputs. Data released to a separate library.
"""
from project43 import project
from repair41 import (root,read,write,digest,np,torch,norm,unit,zrot,smooth,links,runs,feet,corners,
    limits,speeds,J,cols,update,rig,MotionLibrary,validate,geometry,pose,convert,Rotation,audit,
    ProcessPoolExecutor,shutil)
from src.motion_library import SCHEMA,LAYOUT,RIG,ASSET
from scipy.ndimage import median_filter
import sys
from pathlib import Path

WARNED=('E01','E02','E03','E04','E05','E06','P03','P04','P05')
def paths(k):
    n={'C':('U4source','U41refs'),'S':('U4source','U41refs'),
       'D':('U41source','U41blind'),'N':('U41source','U41blind'),
       'E':('U42source','U42blind'),'P':('U42source','U42blind'),
       'A':('U43source','U43seed'),'B':('U43source','U43seed'),
       'H':('U43testsource','U43testseed'),'K':('U43testsource','U43testseed')}[k[0]]
    return root/n[0]/('CMU' if k[0] in 'CDEAH' else 'STYLE'),root/('U42smooth' if k[0] in 'CSDN' else n[1])

def source(k):
    folder,old=paths(k)
    m=read(old/(k+'.json'))
    f=folder/(k+'.npz')
    assert m['input_hash']==digest(f)
    i=m['start']
    n=m['steps']+1
    with np.load(f) as arr:
        r=arr['p'][i:i+n]
        p=smooth(r,1.2)
        scale=.794/np.median(norm(p[:,[3,10]]-p[:,[4,11]])+norm(p[:,[4,11]]-p[:,[5,12]]))
        assert np.isclose(scale,m['qa']['scale'])
        h=arr['heights'][i:i+n]*scale
    v=p[:,3]-p[:,10]
    yaw=smooth(np.unwrap(np.arctan2(-v[:,0],v[:,1])),1)
    p=(p-p[0,0]*[1,1,0])@zrot(yaw[0])*scale
    p0=p[:,0].copy()
    p0[:,2]+=.0494+.08705-(p[:,[5,12],2]-smooth(np.maximum(h-.008,0),.65)).min(1)
    p0[:,2]=smooth(p0[:,2],1.3)
    arm=unit(p[:,[8,15]]-p[:,[7,14]])*.215+unit(p[:,[9,16]]-p[:,[8,15]])*.205
    assert digest(old/(k+'.npz'))==m['ref_hash']
    with np.load(old/(k+'.npz')) as a: seed=dict(a)
    assert np.allclose(h,seed['heights'])
    return m,p,(p0,arm,h),seed

def contacts(p,h,may_run=False):
    """Low planar ankle OR toe speed anchors support. A fast swing is not evidence
    of flight in the other foot. For running require a separate ballistic cue."""
    n=len(p)
    raw=p[:,[5,6,12,13]].reshape(n,2,2,3)
    rate=norm(np.gradient(raw[...,:2],axis=0))*30
    speed=rate.min(-1)
    level=raw[...,2]
    drift=np.zeros((n,2))
    anchors=(speed<.29)&(h<.085)
    for j in range(2):
        ids=[];z=[]
        for seg in runs(anchors[:,j]):
            if len(seg)<3:continue
            keep=seg[speed[seg,j]<=np.median(speed[seg,j])+.02]
            ids.append(float(np.median(keep)))
            z.append(float(np.median(h[keep,j])))
        if ids:
            drift[:,j]=np.interp(np.arange(n),ids,z)
    clean=smooth(np.maximum(0.,h-drift),.60)
    vbody=norm(np.gradient(p[:,0,:2],axis=0))*30
    weight=clean+.045*speed
    score=weight[:,0]-weight[:,1]
    single=median_filter((score>0).astype(int),size=3,mode='nearest')
    flight=np.zeros(n,bool)
    if may_run:
        az=np.gradient(np.gradient(smooth(p[:,0,2],1.15)))*900
        evidence=(vbody>1.35)&(speed.min(1)>.65)&(clean.min(1)>.010)&(az<-2.0)
        for seg in runs(evidence):
            if len(seg)>=2:flight[seg]=True
    stance=(speed<.42)&(clean<.023)
    stance[np.arange(n),single]=True
    stance[flight]=False
    # Smooth short false contact islands without bridging a recorded flight.
    for j in range(2):
        for seg in runs(~stance[:,j]):
            if len(seg)<=2 and not flight[seg].any() and speed[seg,j].max()<.7:stance[seg,j]=True
        for seg in runs(stance[:,j]):
            if len(seg)<3 and stance[seg,1-j].all():stance[seg,j]=False
    assert np.all(stance.any(1)==~flight)
    return stance,clean,drift,flight,speed

def rising(y):
    y=np.clip(y,0.,1.)
    return y*y*(3.-2.*y)

def support_target(p,x0,h,stance,flight,*,toe=False,board=False):
    n=len(p)
    P,R=pose(x0)
    ankle=P[:,feet].copy()
    direction=R[:,feet][...,0].copy()
    direction[:,:,2]=0.
    front=unit(direction)
    if board:
        # CMU 134_12 is recorded on a moving skateboard. The training scene
        # has a fixed floor. Replace only the prop-dependent foot placements.
        d=np.gradient(p[:,0,:2],axis=0)
        angle=np.arctan2(d[:,1],d[:,0])
        yaw=np.arctan2(x0[:,6],x0[:,3])
        yaw+=np.clip(np.angle(np.exp(1j*(angle-yaw))),-.4,.4)
        Rb=zrot(smooth(yaw,2.))
        front=np.tile(Rb[:,None,:,0],(1,2,1))
        loc=p[:,None,0,:2]+Rb[:,None,:2,1]*np.array([.11,-.11])[None,:,None]-.045*front[:,:,:2]
        ankle[:,:,:2]=loc
    up=np.broadcast_to([0.,0.,1.],front.shape)
    right=np.cross(up,front)
    targets=h.copy()
    xy=ankle[:,:,:2].copy()
    yaw=np.unwrap(np.arctan2(front[:,:,1],front[:,:,0]),axis=0)
    heel=np.zeros_like(h)
    for j in range(2):
        for seg in runs(stance[:,j]):
            # Anchor the footprint to a robust mean, not to a single noisy frame.
            xy[seg,j]=np.median(xy[seg,j],axis=0)
            yaw[seg,j]=np.median(yaw[seg,j])
            targets[seg,j]=0.
            if toe:
                heel[seg,j]=.019
        for seg in runs(~stance[:,j]):
            a,b=max(0,seg[0]-1),min(n-1,seg[-1]+1)
            t=(seg-a)/max(1,b-a)
            left=bool(stance[a,j])
            right=bool(stance[b,j])
            u=rising(t) if left and right else t
            mix=.98 if board else .46
            xy[seg,j]=(1.-mix)*xy[seg,j]+mix*((1-u[:,None])*xy[a,j]+u[:,None]*xy[b,j])
            yaw[seg,j]=(1.-mix)*yaw[seg,j]+mix*((1-u)*yaw[a,j]+u*yaw[b,j])
            f=np.minimum(1.,np.minimum((seg-a)/2 if left else 1.,(b-seg)/2 if right else 1.))
            dist=norm(xy[b,j]-xy[a,j])
            arch=(np.sin(t*np.pi) if left and right else f)
            guide=np.minimum(.042,dist*.073)*arch
            if board:
                if j==0 and seg[-1]>=70:
                    guide=np.maximum(guide,np.minimum(.171,h[seg,j]))
                targets[seg,j]=np.maximum(guide,.043*arch)
            else:
                targets[seg,j]=np.maximum(guide,h[seg,j])
            targets[seg,j]=np.maximum(.023*f,targets[seg,j]*np.minimum(1.,f*1.3))
            if toe:heel[seg,j]=.014
    R=zrot(yaw.ravel()).reshape(n,2,3,3)
    if toe:
        a=np.arcsin(heel/.23)
        pitch=Rotation.from_rotvec(np.stack([0*a,a,0*a],axis=-1).reshape(-1,3)).as_matrix()
        R=R@pitch.reshape(n,2,3,3)
    offsets=corners@R.transpose(0,1,3,2)
    t=offsets.copy()
    t[...,:2]+=xy[:,:,None,:]
    t[...,2]+=targets[:,:,None]-offsets[...,2].min(2,keepdims=True)
    return t,targets

def plan(k,p,src,seed,mode):
    p0,arm,h=src
    n=len(h)
    x0=seed['x'][:-60].astype(float)
    # Fixed-ground tasks exclude the skateboard prop. No raw data is overwritten.
    board=k=='E05'
    toe=k=='E06'
    may_run=k[0] in 'ABHK'
    c,clean,drift,flight,speed=contacts(p,h,may_run)
    if board:
        assert n==92
        c[:]=False
        for a,b,j in [(0,8,1),(8,16,0),(16,25,1),(25,35,0),(34,44,1),
                      (42,55,0),(49,60,1),(57,67,0),(66,78,1),(78,86,0),(85,91,1)]:
            c[a:b+1,j]=True
        c[-2:,0]=True
        flight[:]=False
    if toe and mode in (2,4):toe=False
    if board and mode>=5:
        c[:]=False
        for a,b,j in [(0,7,1),(7,15,0),(15,24,1),(24,34,0),(34,45,1),
                      (43,67,0),(49,58,1),(67,77,1),(77,85,0),(85,91,1)]:
            c[a:b+1,j]=True
        if mode%2==0:
            c[58:68,1]=False
            c[67:78,1]=False
            c[65:80,0]=False
            c[67:72,1]=True
            c[65:71,0]=True
            c[71:80,1]=True
            c[80:86,0]=True
        assert c.any(1).all()
        if mode>=9:
            c[:]=False
            schedule=[(0,7,1),(7,15,0),(15,24,1),(24,34,0),(34,45,1),(43,58,0),
                      (48,65,1),(59,71,0),(71,79,1),(79,86,0),(86,91,1)]
            if mode%3==1:schedule=schedule[:5]+[(42,66,0),(47,60,1),(66,75,1),(75,83,0),(83,91,1),(90,91,0)]
            if mode%3==2:schedule=schedule[:5]+[(42,69,0),(48,62,1),(69,78,1),(78,86,0),(86,91,1)]
            for a,b,j in schedule:c[a:b+1,j]=True
            c[91,0]=True
            assert c.any(1).all()
    t,desired=support_target(p,x0,clean,c,flight,toe=toe,board=board)
    # Preserve the original ankle/toe height proxy alongside calibrated targets.
    # Correct measurable floor drift only, except for explicit prop adaptation.
    drifted=bool(np.quantile(drift,.90)>.018)
    expected=desired if board else clean if drifted else h
    return c,flight,t,desired,expected,drift

def regenerate(k,mode=0):
    m,p,src,arr=source(k)
    p0,arm,h=src
    x0=arr['x'][:-60].astype(float)
    c,flight,target,desired,expected,drift=plan(k,p,src,arr,mode)
    opt=dict(moment=1.7,cycles=16,lock_xy=145.,tol=.051)
    if mode==1:opt.update(moment=2.55,cycles=21,lock_xy=210.)
    if k=='E05':opt.update(replan=True,cycles=28,vel_weight=1.5)
    if mode>=3:
        opt.update(robust=True,moment=2.1,cycles=21,lock_xy=135.,tol=np.array([.042,.043,.071]))
        if k=='E05':opt.update(cycles=28,replan=True)
    if mode>=5:
        opt.update(cycles=25 if k!='E05' else 35,moment={5:3.5,6:5.,7:7.,8:10.}.get(mode,4.),
                   lock_xy=110.,step_scale=.60,vel_weight=.35)
        if k=='E06':
            target[...,:2]-=.10*unit(target[:,:,2]-target[:,:,0])[:,:,None,:2]
            opt['tol']=np.array([.051,.035,.070])
        if k=='E05':
            # Orient the re-planned flat-ground steps toward the direction of
            # travel and retain the source chest heading through the waist.
            yaw=np.unwrap(np.arctan2(x0[:,6],x0[:,3]))
            direction=np.gradient(p0[:,:2],axis=0)
            f=np.unwrap(np.arctan2(direction[:,1],direction[:,0]))
            off=smooth(np.clip(np.angle(np.exp(1j*(f-yaw))),-.85,.85),2.)
            x0[:,3:12]=zrot(yaw+off).reshape(len(x0),-1)
            x0[:,18]=np.clip(x0[:,18]-off,*limits[0])
            x0[:,J+18]=np.array([.0,.0,-.3,.6,-.3,.0]*2)
            x0[:,:3]=p0
            x0[:,2]=np.minimum(x0[:,2],.87)
            target,desired=support_target(p,x0,arr['heights'],c,flight,board=True)
            expected=desired
            opt.update(tol=np.array([.037,.054,.068]),lock_xy=100.,vel_weight=.6)
    if mode>=9:
        opt.update(moment=2.5 if mode<=11 else 1.7,enhance=60 if mode<=11 else 125,lock_xy=160.,
                   tol=np.array([.034,.055,.071]),step_scale=.64,cycles=24)
        if k=='E05':
            opt.update(cycles=40)
    if mode>=15:
        opt.update(polish=9,moment=1.7,enhance=75,lock_xy=130.)
        if k=='E06':opt.update(moment=5.,tol=np.array([.051,.035,.070]))
        if mode>=16:
            opt.update(polish=12,enhance={16:115,17:140,18:185,19:250,20:325,21:70}.get(mode,125),
                       lock_xy=185.)
            if k=='E05':
                opt.update(cycles=31)
    x=project(x0,p0,c,target,flight,**opt)
    oldqa=m['qa']
    qa=oldqa.copy()
    prev=arr['x'].copy()
    arr.update(original_heights=h,legacy_adjusted=arr['adjusted_heights'],heights=expected,
               adjusted_heights=desired,planned_stance=c,flight=flight,floor_drift=drift)
    # Explicit flight is measured against the estimated ballistic height.
    update(arr,qa,(p0,arm,expected),x)
    if flight.any():
        y=arr['x']
        y[:-60,2]+=np.where(flight,desired.min(1),0.)
        y[-60:]=y[-61]
        y[:-61,12:15]=np.gradient(y[:-60,:3],axis=0)[:-1]*30
        arr['contact'],basic=validate(y)
        qa.update(basic)
        P,R=pose(y)
        xyz=convert(torch.tensor(P),inverse=True).numpy()
        quat=Rotation.from_matrix(convert(torch.tensor(R),'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*xyz.shape[:2],4)
        arr.update(bones=P,poses=np.concatenate([xyz,quat],axis=-1))
        qa.update(root_shift_cm=float(norm(y[:-60,:3]-p0).max()*100),speed_ratio=qa['velocity_fraction'])
        audit(arr,qa)
    z=arr['sole'][...,2].min(-1)
    both=(arr['sole'][:-1,...,2]<.01)&(arr['sole'][1:,...,2]<.01)
    slip=norm(np.diff(arr['sole'][...,:2],axis=0))*30
    raw_rms=float(np.sqrt(np.mean((z-h)**2))*100)
    qa.update(raw_sole_rms_cm=raw_rms,calibration='board-to-ground' if k=='E05' else
              'stance-floor' if not np.array_equal(expected,h) else 'unchanged',
              raw_floor_correction_cm=float(drift.max()*100),planned_flight=int(flight.sum()),
              near_peak_mps=float(slip[both].max()),near_p95_mps=float(np.quantile(slip[both],.95)),
              joint_change_deg=float(np.rad2deg(abs(arr['x'][:,18:49]-prev[:,18:49])).mean()),
              end_horizontal_mps=float(norm(np.diff(arr['x'][:-60,:2],axis=0)[-1])*30))
    m.update(qa=qa,previous_qa=oldqa,method='ground43',mode=mode)
    return m,arr

def job(t):
    k,out,mode=t
    m,arr=regenerate(k,mode)
    q=m['qa']
    if out:
        path=out/(k+'.npz')
        assert not path.exists()
        np.savez(path,**arr)
        m['ref_hash']=digest(path)
        write(out/(k+'.json'),m)
    keys=['id_feasible','slip_mps','sole_rms_cm','raw_sole_rms_cm','root_shift_cm','max_depth_mm','near_peak_mps','end_horizontal_mps','airborne']
    print(k,mode,'/'.join(q['warnings']) or 'OK',' '.join(f'{q[f]:.3f}' for f in keys),q['calibration'],flush=True)
    return m

if __name__=='__main__':
    run=sys.argv[1]
    mode=int(sys.argv[2])
    seq=sys.argv[3:] or list(WARNED)
    if seq[0]=='train':seq=list(read(root/'U43seed/manifest.json'))
    if seq[0]=='new':seq=list(read(root/'U43testseed/manifest.json'))
    assert run.isidentifier()
    dest=root/run
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=min(len(seq),5)) as pool:
        bank=dict(zip(seq,pool.map(job,[(k,dest,mode) for k in seq])))
    write(dest/'manifest.json',bank)
    print('done',sum(not m['qa']['warnings'] for m in bank.values()),'/',len(bank))
