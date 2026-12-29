"""Project U4.0 references to stance and support-wrench constraints. CPU only."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import sys,shutil
from concurrent.futures import ProcessPoolExecutor
from u4_prepare import root,read,write
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
import torch
torch.set_num_threads(1)
from src.u4_ik import rig,fk,tensor,feet,norm,links,corners,speeds,limits,unit,zrot,smooth,runs,penalty
from src.u4_check import audit,collisions
from src.motion_library import digest,validate,geometry,SCHEMA,RIG,ASSET,LAYOUT,MotionLibrary
from src.spec import convert
base=root/'U4refs'
J=np.r_[5:11,18:24]
cols=np.r_[0:3,J+18]
bodies=[rig['bodies'][k] for k in fk.names]
masses=np.array([b['mass'] for b in bodies])
com_local=np.array([b['com'] for b in bodies])
Ilocal=np.array([b['inertia'] for b in bodies])
g0=9.81*masses.sum()
def pose(x):
    pos,rot,*_=fk(*[tensor(u) for u in (x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:15],x[:,15:18],x[:,18:49],x[:,49:])])
    return pos.numpy(),rot.numpy()
def triangulate(m):
    src=root/'U4source'/('CMU' if m['key'].startswith('C') else 'STYLE')
    src=src/(m['key']+'.npz')
    assert digest(src)==m['input_hash']
    i=m['start']
    f=np.load(src)
    n=m['steps']+1
    p=smooth(f['p'][i:i+n],1.2)
    scale=.794/np.median(norm(p[:,[3,10]]-p[:,[4,11]])+norm(p[:,[4,11]]-p[:,[5,12]]))
    h=f['heights'][i:i+n]*scale
    lateral=p[:,3]-p[:,10]
    yaw=smooth(np.unwrap(np.arctan2(-lateral[:,0],lateral[:,1])),1)
    p=(p-p[0,0]*[1,1,0])@zrot(yaw[0])*scale
    p0=p[:,0].copy()
    p0[:,2]+=.0494+.08705-(p[:,[5,12],2]-smooth(np.maximum(h-.008,0),.65)).min(1)
    p0[:,2]=smooth(p0[:,2],1.3)
    arm=unit(p[:,[8,15]]-p[:,[7,14]])*.215+unit(p[:,[9,16]]-p[:,[8,15]])*.205
    return p0,arm,h

def update(arr,qa,src,x):
    p0,arm,h=src
    n=len(x)
    assert np.allclose(arr['heights'],h)
    full=np.zeros((n+60,80),dtype=np.float32)
    full[:n]=x
    # Selected source windows have no jumps. Use the lower of the two sole heights.
    full[:n,2]-=geometry(full[:n])[2][...,2].min((1,2))
    full[:n-1,12:15]=np.gradient(full[:n,:3],axis=0)[:-1]*30
    full[:n-1,17]=np.gradient(np.unwrap(np.arctan2(full[:n,6],full[:n,3])))[:-1]*30
    full[:n-1,49:]=np.gradient(full[:n,18:49],axis=0)[:-1]*30
    full[n:]=full[n-1]
    contact,basic=validate(full)
    assert basic['sole_min_m']>=-1e-5
    qa.update(basic)
    P,R=pose(full)
    xyz=convert(tensor(P),inverse=True).numpy()
    quat=Rotation.from_matrix(convert(tensor(R),'rotation',True).numpy().reshape(-1,3,3)).as_quat().reshape(*xyz.shape[:2],4)
    wrist=P[:n,links('wrist_deviation')]-P[:n,links('shoulder_yaw')]
    qa.update(wrist_rms_cm=float(np.sqrt(np.mean(norm(wrist-arm)**2))*100),speed_ratio=qa['velocity_fraction'],root_shift_cm=float(norm(full[:n,:3]-p0).max()*100))
    arr.update(x=full,bones=P,poses=np.concatenate([xyz,quat],axis=-1),contact=contact)
    audit(arr,qa)

def mat(a):
    n=len(a)
    a=a.reshape(n,-1,15)
    return sp.bsr_matrix((a,np.arange(n),np.arange(n+1)),shape=(n*a.shape[1],n*15)).tocsr()
def dmat(n,k,l):
    return sp.kron(sp.diags([-1,1] if k==1 else [1,-2,1],np.arange(k+1),shape=(n-k,n),dtype=float),sp.eye(l),format='csr')
def solve(x0,h,orig_h,src,mode=0):
    n=len(x0)
    p0,arm,_=src
    x=x0.copy()
    Pold,Rold=pose(x0)
    ankle=Pold[:,feet]
    speed=norm(np.gradient(ankle[:,:,:2],axis=0))*30
    c=(h<=.014)&(speed<.52)
    score=h+.037*speed
    c[np.arange(n),score.argmin(-1)]=True
    for j in range(2):
        for seg in runs(~c[:,j]):
            if len(seg)<3 and speed[seg,j].mean()<.64:c[seg,j]=True
    contact=c
    hs=np.clip(.45*h+.55*orig_h,0,.3)
    desired=np.where(c,0,np.maximum(.019,hs))
    initial=x0[:,cols]
    chain=np.zeros((len(bodies),len(J)))
    for i in range(len(bodies)):
        b=i
        while b:
            chain[i,J==b-1]=1
            b=fk.parents[b-1]
    z=Rold[:,feet][...,0].copy()
    z[:,:,2]=0.
    z=unit(z)
    unit_z=np.broadcast_to([0.,0.,1.],z.shape)
    orient=np.stack([z,np.cross(unit_z,z),unit_z],axis=-1)
    off=orient@corners.T
    target=ankle[:,:,None,:]+off.transpose(0,1,3,2)
    target[...,2]=desired[:,:,None]
    diff=dmat(n,1,15)
    acc=dmat(n,2,15)
    lock=dmat(n,1,24)
    active=set()
    for step in range(12):
        P,R=pose(x)
        footpos=P[:,feet,None]+corners@R[:,feet].transpose(0,1,3,2)
        anchor=P[:,J+1]
        axes=(R[:,J+1]@fk.axes.numpy()[J,:,None])[...,0]
        def jac(t,pts):
            v=pts[:,:,None]-anchor[:,None]
            d=np.cross(axes[:,None],v)*chain[t][None,:,:,None]
            return np.concatenate([np.broadcast_to(np.eye(3),(*pts.shape[:2],3,3)),d.transpose(0,1,3,2)],-1)
        feetjac=jac(np.repeat(feet,4),footpos.reshape(n,8,3)).reshape(n,2,4,3,15)
        centers=P+(R@com_local[...,None])[...,0]
        jaccom=jac(np.arange(len(bodies)),centers)
        I=R@Ilocal@R.transpose(0,1,3,2)
        w=Rotation.from_matrix((R[1:]@R[:-1].transpose(0,1,3,2)).reshape(-1,3,3)).as_rotvec().reshape(n-1,-1,3)*30
        alpha=np.diff(w,axis=0)*30
        w=(w[1:]+w[:-1])*.5
        f=masses[None,:,None]*(np.diff(centers,n=2,axis=0)*900+[0.,0.,9.81])
        torque=(I[1:-1]@alpha[...,None])[...,0]+np.cross(w,(I[1:-1]@w[...,None])[...,0])
        # Desired CoP lies within a supporting sole or between two stance soles.
        fp=footpos.mean(2)
        fp[:,:,2]=0
        cp=fp.copy()
        cp+=.015*orient[:,:,:,0]*(-1)
        center=(centers*masses[None,:,None]).sum(1)/masses.sum()
        v=cp[:,1]-cp[:,0]
        t=np.clip(((center-cp[:,0])*v).sum(1)/np.maximum((v*v).sum(1),1e-6),.14,.86)
        t=np.where(contact[:,0],np.where(contact[:,1],t,0),1.)
        goal=(cp[:,0]+v*t[:,None])[1:-1]
        radii=centers[1:-1]-goal[:,None]
        mom=(torque+np.cross(radii,f)).sum(1)
        angjac=chain[None,:,:,None]*axes[:,None]
        angjac=np.pad(angjac,((0,0),(0,0),(3,0),(0,0)))
        deriv=[]
        for j,b in enumerate([1,-2,1]):
            cm=jaccom[j:j+n-2].transpose(0,1,3,2)
            fld=cm*(900*b*masses[None,:,None,None])
            dd=np.cross(radii[:,:,None],fld)+(angjac[j:j+n-2]@I[1:-1])*900*b
            if j==1:dd+=np.cross(cm,f[:,:,None])
            deriv.append(dd.sum(1).transpose(0,2,1))
        M=sum(sp.hstack([sp.csr_matrix((3*(n-2),15*j)),mat(db),sp.csr_matrix((3*(n-2),15*(2-j)))]) for j,db in enumerate(deriv))
        A=[];B=[]
        def ls(a,b,factor):
            scale=np.broadcast_to(factor,b.shape).reshape(-1)
            A.append(a.multiply(scale[:,None]));B.append(-b.reshape(-1)*scale)
        delta=x[:,cols]-initial
        ls(sp.eye(n*15),delta,np.r_[[1.8,1.8,2.5],np.full(12,.13)])
        ls(sp.eye(n*15),delta*0,np.r_[[.6,.6,.6],np.full(12,.08)])
        ls(diff,np.diff(x[:,cols],axis=0),np.r_[[.8,.8,1.],np.full(12,.1)])
        ls(acc,np.diff(x[:,cols],axis=0,n=2),np.r_[[20.,20.,20.],np.full(12,.4)])
        jt=mat(feetjac)
        ls(jt,footpos-target,np.where(contact[:,:,None,None],np.array([.65,.65,13.]),np.array([.85,.85,3.])))
        ls(lock@jt,np.diff(footpos,axis=0),np.where((c[1:]&c[:-1])[:,:,None,None],20.,.2))
        ls(M,mom,np.array([.73,.73,.16])/g0)
        # Linearized contact response near the stance limits of the feet.
        lat=R[:,0,:,1]
        lateral=(footpos*lat[:,None,None,:]).sum(-1)
        gap=lateral[:,0,:,None]-lateral[:,1,None,:]
        dz=np.einsum('nfkij,ni->nfkj',feetjac,lat)
        Afoot=dz[:,0,:,None,:]-dz[:,1,None,:,:]
        ls(mat(Afoot),gap-.006,np.where(gap<.009,18.,0.))
        if step in (3,7):
            pairs=collisions(P,R)[1]
            active.update(k for k in pairs if 'ankle_roll' not in k)
        if active:
            q=tensor(x[:,18:49]).requires_grad_()
            base=tensor(x[:,:3])
            pj,rj,*_=fk(base,tensor(R[:,0]),base,base,q,q)
            for k in sorted(active):
                v=penalty(pj,rj,[k])
                a=torch.autograd.grad(v,q,retain_graph=True)[0].numpy()[:,J]
                length=norm(a).clip(1e-8)
                ls(mat(np.pad(a/length[:,None],((0,0),(3,0)))),length*.6,14.)
        a=sp.vstack(A,format='csr')
        b=np.concatenate(B)
        dx=spsolve(a.T@a,a.T@b).reshape(n,15)
        tau=.85 if step<5 else .93
        x[:,cols]+=tau*dx
        x[:,18:49]=x[:,18:49].clip(*limits.T)
        for seq in [x[:,18:49],x[::-1,18:49]]:
            for i in range(1,n):seq[i]=seq[i-1]+np.clip(seq[i]-seq[i-1],-speeds/30,speeds/30)
    P,R=pose(x)
    pairs=sorted(collisions(P,R)[1])
    if pairs and any('hand' in k for k in pairs):
        arm=np.r_[11:18,24:31]
        anchor=tensor(x[:,18:49].copy())
        u=anchor[:,arm].clone().requires_grad_()
        opt=torch.optim.LBFGS([u],max_iter=60,line_search_fn='strong_wolfe')
        base=tensor(x[:,:3])
        def closure():
            opt.zero_grad()
            theta=anchor.clone()
            theta[:,arm]=u
            pp,rr,*_=fk(base,tensor(R[:,0]),base,base,theta,theta)
            d=u-anchor[:,arm]
            lo,hi=tensor(limits[arm].T)
            loss=d.square().sum()+3*d.diff(dim=0).square().sum()+20*d.diff(n=2,dim=0).square().sum()
            loss+=2500*penalty(pp,rr,pairs)
            loss+=500*(u-u.clamp(lo,hi)).square().sum()
            loss+=500*(u.diff(dim=0).abs()-tensor(speeds[arm])/30*.998).relu().square().sum()
            loss.backward()
            return loss
        opt.step(closure)
        angles=u.detach().numpy().clip(*limits[arm].T)
        for seq in [angles,angles[::-1]]:
            for i in range(1,n):seq[i]=seq[i-1]+np.clip(seq[i]-seq[i-1],-speeds[arm]/30,speeds[arm]/30)
        x[:,arm+18]=angles
    return x

def repair(job):
    key,dest=job
    m=read(base/(key+'.json'))
    arr=dict(np.load(base/(key+'.npz')))
    assert digest(base/(key+'.npz'))==m['ref_hash']
    qa=m['qa'].copy()
    src=triangulate(dict(m,key=key))
    old=m['qa']
    prev=arr.copy()
    if old['warnings']:
        x=solve(arr['x'][:-60].astype(float),arr['adjusted_heights'],arr['heights'],src)
        update(arr,qa,src,x)
        print(key,qa['warnings'],[round(qa[i],4) for i in ['id_feasible','slip_mps','sole_rms_cm','root_shift_cm','wrist_rms_cm','max_depth_mm']],qa['pairs'],flush=True)
        if dest:
            assert not qa['warnings']
            np.savez(dest/(key+'.npz'),**arr)
            m['qa']=qa
            m['ref_hash']=digest(dest/(key+'.npz'))
            write(dest/(key+'.json'),m)
    elif dest:
        for ext in ('.npz','.json'):
            shutil.copyfile(base/(key+ext),dest/(key+ext))
        assert digest(dest/(key+'.npz'))==m['ref_hash']
    n=m['steps']+1
    def motion_error(a,b):
        dist=norm((a-b)[:n])*100
        return dict(rms_cm=float(np.sqrt(np.mean(dist**2))),max_cm=float(dist.max()))
    changes=dict(root=motion_error(arr['bones'][:,0],prev['bones'][:,0]),
        ankle=motion_error(arr['bones'][:,feet],prev['bones'][:,feet]),
        wrist_world=motion_error(arr['bones'][:,links('wrist_deviation')],prev['bones'][:,links('wrist_deviation')]),
        heel_toe=motion_error(arr['sole'],prev['sole']),
        joint_mae_deg=float(np.rad2deg(np.abs(arr['x'][:n,18:49]-prev['x'][:n,18:49])).mean()))
    assert np.array_equal(prev['heights'],arr['heights']) and len(prev['x'])==len(arr['x'])
    assert np.array_equal(prev['adjusted_heights'],arr['adjusted_heights'])
    return m,dict(before=old,after=qa,changes=changes,modified=bool(old['warnings']))

if __name__=='__main__':
    dest=None if len(sys.argv)>1 else root/'U41refs'
    original=read(base/'manifest.json')
    if dest:dest.mkdir(exist_ok=False)
    jobs=[(k,dest) for k in (sys.argv[1:] or original.keys())]
    with ProcessPoolExecutor(max_workers=min(5,len(jobs))) as exe:
        results=list(exe.map(repair,jobs))
    if dest:
        bank={k:m for (k,_),(m,_) in zip(jobs,results)}
        before_after={k:record for (k,_),(_,record) in zip(jobs,results)}
        assert len(bank)==30 and sum(v['modified'] for v in before_after.values())==14
        lib=dest/'library'
        lib.mkdir()
        cfg=read(base/'library/library.json')
        cfg['adjusted_heights']='Original U4.0 preprocessed targets retained for comparison. See sole for measured FK corner positions after repair.'
        xs,cs=[],[]
        for item in cfg['clips']:
            k=item['id']
            m=bank[k]
            assert m['start']==original[k]['start'] and m['steps']==original[k]['steps']
            assert not m['qa']['warnings']
            item['qa']=m['qa']
            item['usage']='development and training'
            data=np.load(dest/(k+'.npz'))
            xs.append(data['x'])
            cs.append(data['contact'])
        for name,arrays in [('states',xs),('contacts',cs)]:
            file=lib/(name+'.npy')
            np.save(file,np.concatenate(arrays))
            cfg['files'][file.name]=digest(file)
        write(lib/'library.json',cfg)
        db=MotionLibrary(lib)
        for item,x,c in zip(cfg['clips'],xs,cs):
            a,b=db.get(item['id'])
            assert np.array_equal(a,x) and np.array_equal(b,c)
        write(dest/'comparison.json',before_after)
        write(dest/'manifest.json',bank)
        print('READY',digest(dest/'manifest.json'))
