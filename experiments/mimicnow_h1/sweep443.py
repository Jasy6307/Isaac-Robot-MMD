"""Arm clearance throughout each interpolated 30 Hz interval. Foot targets and source time are fixed."""
from prep443 import U,np,read,digest,save,sample,batch,sys
from ground43 import smooth,zrot,unit,pose,links,Rotation,audit,validate,norm,convert
from src.u4_ik import fk,limits,speeds,penalty,tensor,torch
from subframe443 import scan
from release443 import choose

def improve(x,pairs,folded):
    # Local limb separations are invariant to the common translation and pelvis rotation.
    n=len(x)
    idx=np.r_[11:15,24:28]
    fixed=tensor(x[:,18:49])
    anchor=fixed[:,idx].clone()
    u=anchor.clone()
    if folded:
        # Keep a single crossing order across the entire folded-arm pose.
        u[:]=u[0].clone()
    u.requires_grad_()
    fractions=tensor(np.arange(4)/4)[:,None]
    lo,hi=tensor(limits[idx].T)
    base=tensor(np.zeros((4*n-3,3)))
    R=tensor(np.broadcast_to(np.eye(3),(4*n-3,3,3)).copy())
    opt=torch.optim.LBFGS([u],max_iter=76,history_size=16,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad()
        q=fixed.clone()
        q[:,idx]=u
        seq=q[:-1,None]+(q[1:]-q[:-1])[:,None]*fractions
        allq=torch.cat([seq.flatten(0,1),q[-1:]])
        P,O=fk(base,R,base,base,allq,allq)[:2]
        d=u-anchor
        e=d.square().sum()+3*d.diff(dim=0).square().sum()+12*d.diff(dim=0,n=2).square().sum()
        e+=380*(u-u.clamp(lo,hi)).square().sum()
        e+=650*(u.diff(dim=0).abs()-tensor(speeds[idx])*.99/30).relu().square().sum()
        e+=4200*penalty(P,O,sorted(pairs))
        e.backward()
        return e
    opt.step(loss)
    a=u.detach().numpy().clip(*limits[idx].T)
    for seq in (a,a[::-1]):
        for j in range(1,len(a)):seq[j]=seq[j-1]+np.clip(seq[j]-seq[j-1],-speeds[idx]*.99/30,speeds[idx]*.99/30)
    x[:,idx+18]=a
    x[:-1,idx+49]=np.gradient(a,axis=0)[:-1]*30

def refresh(arr,qa,x,d):
    n=d['steps']+1
    full=np.vstack([x,np.tile(x[-1],(60,1))]).astype('f')
    contact,basic=validate(full)
    P,R=pose(full)
    xyz=convert(torch.tensor(P),inverse=True).numpy()
    quat=Rotation.from_matrix(convert(torch.tensor(R),'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*xyz.shape[:2],4)
    p=smooth(sample(d)[0],1.2)
    lat=p[:,3]-p[:,10]
    yaw=smooth(np.unwrap(np.arctan2(-lat[:,0],lat[:,1])),1)
    p=p@zrot(yaw[0])
    target=unit(p[:,[8,15]]-p[:,[7,14]])*.215+unit(p[:,[9,16]]-p[:,[8,15]])*.205
    wrist=P[:n,links('wrist_deviation')]-P[:n,links('shoulder_yaw')]
    qa.update(basic,wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist-target)**2))*100),
              speed_ratio=basic['velocity_fraction'])
    arr.update(x=full,contact=contact,bones=P,poses=np.concatenate([xyz,quat],axis=-1))
    audit(arr,qa)
    qa['native_id']=float(arr['id_ok'][:n-2].mean())
    if qa['native_id']<.8:qa['warnings'].append('原段动力学')
    if qa['native_rms_cm']>2:qa['warnings'].append('原段足高')
    if qa['end_mps']>.55:qa['warnings'].append('收尾')
    if qa['false_air']:qa['warnings'].append('非计划离地')

def run(job):
    k,d,folder=job
    final=U/folder/(k+'.npz')
    if final.exists():return k,'cached'
    src=choose(k,d)
    path=U/'r0'/(k+'.npz') if src is None else U/src['run']/(k+'.npz')
    meta=read(path.with_suffix('.json'))
    assert meta['ref_hash']==digest(path)
    a=scan(path)
    with np.load(path) as f:arr=dict(f)
    x=arr['x'][:-60].astype(float)
    pairs=set(a['hits'])
    assert pairs
    tmp=final.with_suffix('.tmp.npz')
    for j in range(3):
        improve(x,pairs,k=='S13' and j==0)
        refresh(arr,meta['qa'],x,d)
        np.savez(tmp,**arr)
        res=scan(tmp)
        if max(res['intermediate_mm'],res['integer_mm'])<=1:break
        pairs.update(res['hits'])
    tmp.rename(final)
    meta.update(before=meta['ref_hash'],ref_hash=digest(final),projected_pairs=sorted(pairs),intermediate_mm=res['intermediate_mm'])
    if res['intermediate_mm']>1:meta['qa']['warnings'].append('帧间碰撞')
    save(final.with_suffix('.json'),meta)
    return k,meta['qa']['warnings'] or 'ok',*(round(v,3) for v in (res['intermediate_mm'],res['integer_mm'],meta['qa']['native_id'],meta['qa']['wrist_rms_cm']))
if __name__=='__main__':
    folder,workers,*keys=sys.argv[1:]
    (U/folder).mkdir(exist_ok=True)
    data=read(U/'sources.json')
    batch(run,[(k,data[k],folder)for k in keys],int(workers))
