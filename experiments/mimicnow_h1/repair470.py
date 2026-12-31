"""Offline reference-only constrained projection. No policy, score or rollout inputs."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
import sys,time,json
from pathlib import Path
import numpy as np, scipy.sparse as sp,clarabel,torch
from scipy.spatial.transform import Rotation
from src.u4_ik import fk,rig,tensor,corners,feet,limits,speeds
from src.motion_library import geometry
from bank466 import L,read,digest,save,SEAL,U as BANK
torch.set_num_threads(1)
U=BANK.parent/'U470'
def motions():
    assert digest(L/'seal.json')==SEAL
    m=read(L/'manifest.json')
    return {k:v for k,v in m.items() if '跳跃与落地' in v['name']}
def original(k):
    v=motions()[k];f=L/v['path']
    assert digest(f)==v['ref_hash']
    with np.load(f) as a:return a['x'].astype(float),len(a['com']),v

def wrench(P,R):
    # Wrench about the pelvis. All inertias are in H1 link axes.
    bodies=[rig['bodies'][k] for k in fk.names]
    masses=np.array([b['mass'] for b in bodies])
    centers=P+(R@np.array([b['com'] for b in bodies])[...,None])[...,0]
    I=R@np.array([b['inertia'] for b in bodies])@R.transpose(0,1,3,2)
    dr=R[1:]@R[:-1].transpose(0,1,3,2)
    w=Rotation.from_matrix(dr.reshape(-1,3,3)).as_rotvec().reshape(len(P)-1,-1,3)*30
    alpha=np.diff(w,axis=0)*30
    w=(w[1:]+w[:-1])*.5
    force=masses[None,:,None]*(np.diff(centers,n=2,axis=0)*900+[0.,0.,9.81])
    I=I[1:-1]
    torque=(I@alpha[...,None])[...,0]+np.cross(w,(I@w[...,None])[...,0])
    torque+=np.cross(centers[1:-1]-P[1:-1,:1],force)
    for j in range(len(fk.parents),0,-1):
        force[:,fk.parents[j-1]]+=force[:,j]
        torque[:,fk.parents[j-1]]+=torque[:,j]
    axes=(R[1:-1,1:32]@fk.axes.numpy()[...,None])[...,0]
    lever=P[1:-1,1:32]-P[1:-1,:1]
    free=((torque[:,1:32]-np.cross(lever,force[:,1:32]))*axes).sum(-1)
    return np.column_stack([force[:,0],torque[:,0],free])

bodies=[rig['bodies'][k] for k in fk.names]
mass=np.array([b['mass'] for b in bodies])
local=np.array([b['com'] for b in bodies])
inertia=np.array([b['inertia'] for b in bodies])
effort=np.array([v['effort'] for v in rig['joints']])
anc=np.zeros((35,31))
for i in range(1,35):
    anc[i]=anc[fk.parents[i-1]]
    if i<=31:anc[i,i-1]=1.
J=np.r_[0:3,5:11,18:24]
ix=np.r_[0:6,J+6];D=len(ix)
def poses(x):
    t=tensor(x)
    p,r,*_=fk(t[:,:3],t[:,3:12].reshape(-1,3,3),t[:,12:15],t[:,15:18],t[:,18:49],t[:,49:])
    return p.numpy(),r.numpy()
def linearize(x):
    p,r=poses(x);n=len(p)
    c=p+np.einsum('tijk,ik->tij',r,local)
    axes=np.einsum('tijk,ik->tij',r[:,1:32],fk.axes.numpy())
    dirs=np.concatenate([np.broadcast_to(np.eye(3),(n,3,3)),axes],1)
    W=np.concatenate([np.ones((35,3)),anc],1)[None,:,:,None]*dirs[:,None]
    origins=p[:,[0]*3+list(range(1,32))]
    def jac(points,omega):
        return np.concatenate([np.broadcast_to(np.eye(3),(*points.shape[:2],3,3)),np.cross(omega,points[:,:,None]-origins[:,None])],2)
    V=jac(c,W)
    I=r@inertia@r.transpose(0,1,3,2)
    M=np.einsum('tijk,tihk->tjh',V*mass[None,:,None,None],V[:,:,ix])
    M[:,3:,3:]+=np.einsum('tijk,tihk->tjh',W@I,W[:,:,ix[3:]-3])
    sole=(p[:,feet,None]+corners@r[:,feet].transpose(0,1,3,2)).reshape(n,8,3)
    foot=jac(sole,W[:,feet].repeat(4,axis=1)).transpose(0,1,3,2)
    return p,r,sole,foot,M
def apply(x,d):
    y=x.copy()
    y[:,:3]+=d[:,:3]
    y[:,3:12]=(Rotation.from_rotvec(d[:,3:6]).as_matrix()@x[:,3:12].reshape(-1,3,3)).reshape(-1,9)
    y[:,18+J]+=d[:,6:]
    return y
def diff(x,x0):
    R=x[:,3:12].reshape(-1,3,3)@x0[:,3:12].reshape(-1,3,3).transpose(0,2,1)
    return np.column_stack([x[:,:3]-x0[:,:3],Rotation.from_matrix(R).as_rotvec(),x[:,18+J]-x0[:,18+J]])
def blocks(a):return sp.block_diag(list(a),format='csr')
def capsule_distance(x):
    p,r=poses(x)
    def segment(k):
        j=fk.names.index(k)
        obj=rig['bodies'][k]['colliders'][0]
        M=np.array(rig['usd_to_h1'])@np.array(obj['usd_local_matrix'])[:3]
        return p[:,j]+r[:,j]@M[:,3],r[:,j]@M[:,2]*(obj['height']/2),obj['radius']
    u,d,a=segment('right_hip_pitch')
    out=[]
    for name in ('left_hip_pitch','right_hand'):
        v,e,b=segment(name)
        delta=u-v
        def dot(x,y):return (x*y).sum(-1)
        A,B,C=dot(d,d),dot(d,e),dot(e,e)
        D,E=dot(delta,d),dot(delta,e)
        det=np.maximum(A*C-B**2,1e-20)
        vec=[]
        for t in (-np.ones(len(x)),np.ones(len(x)),np.clip((B*E-C*D)/det,-1,1)):
            z=np.clip((E+B*t)/C,-1,1)
            vec.append(delta+d*t[:,None]-e*z[:,None])
        for z in (-1,1):
            vec.append(delta+d*np.clip((B*z-D)/A,-1,1)[:,None]-e*z)
        out.append(np.linalg.norm(vec,axis=-1).min(0)-a-b)
    return np.column_stack(out)
def step(x,x0,ref,it):
    n=len(x);m=n-2
    p,r,sole,F,M=linearize(x)
    old=diff(x,x0).ravel()
    b=wrench(p,r)
    # Fix the candidate contact set throughout, preserve all flight intervals.
    support=ref[1:-1,:,2]<=.0100001
    t,c=np.where(support)
    a=np.arange(8)*np.pi/4
    rays=np.column_stack([np.cos(a)*rig['material']['dynamicFriction'],np.sin(a)*rig['material']['dynamicFriction'],np.ones(8)])
    R=F[t+1,c].transpose(0,2,1)@rays.T
    B=sp.coo_matrix((R.ravel(),(np.broadcast_to(t[:,None,None]*37+np.arange(37)[None,:,None],R.shape).ravel(),
                                    np.broadcast_to(np.arange(len(t)*8).reshape(-1,1,8),R.shape).ravel())),shape=(37*m,len(t)*8)).tocsr()
    B.eliminate_zeros()
    N=n*D;K=m*D;A=m*6;C=B.shape[1];size=N+K+A+C
    X=sp.eye(size,format='csr')
    dx=X[:N];acc=X[N:N+K];sl=X[N+K:N+K+A];forces=X[N+K+A:]
    D2=sp.kron(sp.diags([1.,-2.,1.],[0,1,2],shape=(m,n)),sp.eye(D))
    dyn=blocks(M[1:-1])@acc*900-B@forces
    root=np.arange(m*37).reshape(m,37)[:,:6].ravel()
    dof=np.arange(m*37).reshape(m,37)[:,6:].ravel()
    # Least-squares pose, smoothness and contact displacement. Penalize residual wrench.
    wt=np.tile([40]*3+[10]*3+[6]*len(J),n)
    g=blocks(F[:,:,:,ix].reshape(n,24,D))
    footwt=np.repeat(np.where(ref[:,:,2]<.01,105.,20.),3,axis=1).ravel()
    sm=np.tile([70]*3+[20]*3+[10]*len(J),m)
    Q=sp.diags(wt**2)+g.T@sp.diags(footwt**2)@g+D2.T@sp.diags(sm**2)@D2
    lin=Q@old+g.T@(footwt**2*((sole-ref).ravel()-g@old))
    Q=Q+sp.diags(float(os.getenv('H1_TRUST','.12'))*wt**2)
    sw=np.tile([1.,1.,1.,3.,3.,3.],m)
    H=sp.block_diag([Q,sp.eye(K)*1.e-4,sp.diags(sw**2),sp.eye(C)*.0000004])
    q=np.r_[lin,np.zeros(size-N)]
    eq=[D2@dx-acc,dyn[root]-sl];rhs=[np.zeros(K),-b[:,:6].ravel()]
    mat=[];vec=[]
    def bound(G,low,high):
        mat.extend([G,-G]);vec.extend([np.broadcast_to(high,(G.shape[0],)),np.broadcast_to(-low,(G.shape[0],))])
    mat.append(-forces);vec.append(np.zeros(C))
    # Leave a small margin for neglected higher-order dynamics.
    allow=np.tile(effort*.974,m)
    bound(dyn[dof],-allow-b[:,6:].ravel(),allow-b[:,6:].ravel())
    joints=dx[np.arange(N).reshape(n,D)[:,6:].ravel()]
    bound(joints,(limits[J,0]-x[:,18+J]).ravel(),(limits[J,1]-x[:,18+J]).ravel())
    v=np.diff(x[:,18+J],axis=0)
    bound(joints[len(J):]-joints[:-len(J)],(-.398-v).ravel(),(.398-v).ravel())
    h=ref[:,:,2];now=sole[:,:,2]
    low=np.where(h<=.01,.00008,np.maximum(.0103,h-.035))
    # The lowest corner at the apex remains within 8 mm of the original height.
    from scipy.signal import find_peaks
    peaks=find_peaks(h.min(1),height=.01)[0]
    low[peaks]=np.maximum(low[peaks],h[peaks].min(1)[:,None]-.008)
    upper=np.where(h<=.01,np.minimum(.0097,h+.0015),h+.04)
    upper[peaks,h[peaks].argmin(1)]=h[peaks].min(1)+.008
    bound(g[2::3]@dx,(low-now).ravel(),(upper-now).ravel())
    if os.environ.get('H1_REFINE'):
        dist=capsule_distance(x)
        jacobian=np.zeros((n,2,D))
        for axis in range(6,D):
            dq=np.zeros((n,D));dq[:,axis]=1.e-6
            jacobian[:,:,axis]=(capsule_distance(apply(x,dq))-dist)/1.e-6
        mat.append(-blocks(jacobian)@dx);vec.append(dist.ravel()-.001)
        for begin in np.flatnonzero(np.diff(np.r_[0,h.min(1)>.01,0])==1):
            end=begin+np.argmin(h[begin:].min(1)>.01)
            target=h[begin:end].min(1).max()+.007
            which=np.arange(begin,end)*8+h[begin:end].argmin(1)
            mat.append((g[2::3]@dx)[which]);vec.append(target-now.ravel()[which])
    # Keep end seam and initial state close to the source.
    bound(dx[-D:],-old[-D:]-.0005,-old[-D:]+.0005)
    Aeq=sp.vstack(eq)
    G=sp.vstack(mat)
    constraints=sp.vstack([Aeq,G],format='csc')
    constraints.eliminate_zeros()
    opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=70
    opt.tol_gap_rel=1e-5;opt.tol_feas=1e-7
    sol=clarabel.DefaultSolver(sp.triu(H).tocsc(),q,constraints,np.concatenate(rhs+vec),
          [clarabel.ZeroConeT(Aeq.shape[0]),clarabel.NonnegativeConeT(G.shape[0])],opt).solve()
    if str(sol.status) not in ('Solved','AlmostSolved'):raise ValueError(str(sol.status))
    move=np.array(sol.x[:N]).reshape(n,D)
    return move,np.max(abs(np.array(sol.x[N+K:N+K+A])))
def optimize(k,out,steps=10):
    x0,n,v=original(k);x=x0[:n].copy()
    ref=linearize(x)[2]
    for it in range(steps):
        start=time.time()
        move,sl=step(x,x0[:n],ref,it)
        x=apply(x,move*(.55 if os.environ.get('H1_REFINE') else .85))
        p,r,s,*_=linearize(x)
        w=wrench(p,r);air=ref[1:-1,:,2].min(1)>.01
        print(k,it,round(time.time()-start,2),round(sl,3),np.round(abs(move).max(),5),np.round(abs(w[air,:6]).max(0),2),round(s[:,:,2].min(),5),flush=True)
        np.save(out/f'{k}_{it}.npy',x)
if __name__=='__main__':
    out=U/sys.argv[1];out.mkdir(exist_ok=True)
    for k in sys.argv[2:]:optimize(k,out)
