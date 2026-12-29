"""Reproject the four original dance windows without any model or rollout inputs."""
from repair41 import (root,read,write,digest,ProcessPoolExecutor,pose,np,convert,Rotation,
                      geometry,validate,audit,norm,feet,fk,tensor,links,runs)
from ground43 import support_target
from project43 import project
from dance43_reference import landmarks,refs
import sys

def solve_case(job):
    k,folder=job
    info=read(refs/'manifest.json')[k]
    src=refs/(k+'.npz')
    assert digest(src)==info['hash']
    points,_=landmarks(info)
    p0=points[:,0]
    with np.load(src) as data:
        x0=data['x'][:121].astype(float)
        h=data['source_heights']
    c=h<=.01
    flight=~c.any(1)
    # Original ankle paths translate with both soles very low. Define alternating
    # steps in local frame numbers, without adding or deleting flight samples.
    if k=='D01':
        c[:11,1]=True
        c[101:105]=True
        c[116:,1]=True
    replants={
        'D03':[(0,7,18),(1,19,31),(1,45,51),(0,86,93),(1,94,103),(0,104,111)],
        'D04':[(0,2,10),(0,19,27),(1,28,37)]}
    for side,i,j in replants.get(k,[]):
        c[i:j+1,side]=False
    assert np.array_equal(flight,~c.any(1))
    target,_=support_target(points,x0,h,c,flight)
    opts=dict(robust=True,cycles=26,polish=22,moment=1.7,lock_xy=185.,enhance=115,
              tol=np.array([.050,.050,.065]),step_scale=.64,vel_weight=.35,
              hold_tail=True,ground_weight=120.,waist_limits=True,air_weight=2.)
    if k in ('D01','D03'):
        opts.update(foot_gap=.014,gap_weight=52.,pair_weight=55.,cycles=30)
    if k=='D01':
        opts.update(clearance_pairs=('left_ankle_roll/right_knee_pitch','right_ankle_roll/left_knee_pitch'))
    if k=='D03':
        opts.update(clearance_pairs=('left_hip_pitch/right_hip_pitch',),
                    knee_step=np.where(np.arange(len(h))>=105,.198,1.))
    def repeat(a):return np.concatenate((a,a[-1:]))
    x=project(*map(repeat,(x0,p0,c,target,flight)),**opts)[:-1]
    z=geometry(x)[2][...,2].min((1,2))
    x[~flight,2]-=z[~flight]
    # Restore ballistic COM after snapping stance to the plane. Each flight
    # is bounded by actual takeoff and landing poses and keeps its length.
    com=geometry(x)[3]
    for seg in runs(flight):
        a,b=seg[0]-1,seg[-1]+1
        assert a>=0 and b<len(x)
        u=(seg-a)[:,None]/(b-a)
        target_com=com[a]*(1-u)+com[b]*u
        target_com[:,2]+=4.905*(seg-a)*(b-seg)/900
        x[seg,:3]+=target_com-com[seg]
    y=np.zeros((181,80),np.float32)
    y[:121]=x
    y[:120,12:15]=np.gradient(y[:121,:3],axis=0)[:-1]*30
    y[:120,49:]=np.gradient(y[:121,18:49],axis=0)[:-1]*30
    y[120:,12:18]=0.
    y[120:,49:]=0.
    y[121:]=y[120]
    p,r=pose(y)
    xyz=convert(tensor(p),inverse=True).numpy()
    quat=Rotation.from_matrix(convert(tensor(r),'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*p.shape[:2],4)
    path=folder/(k+'.npz')
    np.savez(path,x=y,poses=np.concatenate((xyz,quat),-1),names=fk.names,source_heights=h)
    _,basic=validate(y)
    wrist=(p[:121,links('wrist_deviation')]-p[:121,:1])-(points[:,1:3]-points[:,:1])
    a=dict(x=y,heights=h)
    qa=dict(wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist)**2))*100),root_shift_cm=float(norm(y[:121,:3]-p0).max()*100))
    audit(a,qa)
    d=a['sole'][...,2].min(-1)-h
    from src.u4_check import dynamics
    qa.update(basic,join=dynamics(p[119:123],r[119:123],geometry(y)[2][119:123]).tolist(),
              ankle_rms_cm=float(100*np.sqrt((norm(p[:121,feet,:2]-points[:,3:5,:2])**2).mean())),
              off_frames=(1+np.flatnonzero(~a['id_ok']&~flight[1:-1])).tolist(),
              peak_h_error_cm=float(100*abs(d).max()),peak_h_frame=int(np.argmax(abs(d))//2))
    print(k,qa,flush=True)
    return dict(info,original_hash=info['hash'],hash=digest(path),min_z=float(y[:,2].min()),
                method='dancefix',planned_stance=c.astype(int).tolist(),max_z_shift_cm=float(abs(y[:121,2]-p0[:,2]).max()*100),sole_rms_cm=qa['sole_rms_cm'],
                wrist_rms_cm=qa['wrist_rms_cm'],precheck=qa)

if __name__=='__main__':
    name=sys.argv[1]
    keys=list(read(refs/'manifest.json'))
    assert name.isidentifier()
    folder=root/name/'inputs'
    folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=len(keys)) as pool:
        rows=dict(zip(keys,pool.map(solve_case,[(k,folder) for k in keys])))
    write(folder/'manifest.json',rows)
