"""Split support / flight certification for Anon H1 at 30Hz with quarter-frame geometry."""
from repair470 import *
from src.u4_check import dynamics,collisions
from src.motion_library import validate
from scipy.spatial.transform import Slerp
from unittest.mock import patch
from physics469 import solve
from src import u4_check
def pack(y):
    x=y.copy()
    x[:,12:15]=np.gradient(x[:,:3],axis=0)*30
    R=x[:,3:12].reshape(-1,3,3)
    w=Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).as_rotvec()*30
    x[:,15:18]=np.vstack([w[0],(w[:-1]+w[1:])/2,w[-1]])
    x[:,49:]=np.gradient(x[:,18:49],axis=0)*30
    x[-1,12:18]=0;x[-1,49:]=0
    return np.vstack([x,np.repeat(x[-1:],60,axis=0)]).astype('f')
def inspect(x,ref):
    validate(x)
    x=x[:-60].astype(float)
    p,r=poses(x);_,_,s,c=geometry(x)
    _,_,s0,c0=geometry(ref[:len(x)])
    z=s[...,2].min((1,2));z0=s0[...,2].min((1,2))
    air=z>.01
    w=wrench(p,r)
    contact=~air[1:-1]
    with patch.object(u4_check,'linprog',solve):ok=dynamics(p,r,s)
    lost=np.where(contact&~ok)[0]+1
    F,T=abs(w[~contact,:3]),abs(w[~contact,3:6])
    duty=(abs(w[~contact,6:])/effort).max()
    ballistic=[];peaks=[]
    for i,j in zip(np.where(np.diff(np.r_[0,air,0])==1)[0],np.where(np.diff(np.r_[0,air,0])==-1)[0]):
        t=np.arange(j-i+2)/30
        A=np.column_stack([np.ones(len(t)),t])
        u=c[i-1:j+1].copy();u[:,2]+=4.905*t*t
        ballistic.append(float(np.linalg.norm(u-A@np.linalg.lstsq(A,u,rcond=None)[0],axis=1).max()*1000))
        peaks.append(float(1000*(max(z[i:j])-max(z0[i:j]))))
    mask=(s[1:,...,2]<.01)&(s[:-1,...,2]<.01)
    slip=np.linalg.norm(np.diff(s[...,:2],axis=0),axis=-1)*30
    t=np.arange(len(x));u=np.arange(4*len(t)-3)/4
    sub=np.column_stack([np.interp(u,t,v) for v in x.T])
    sub[:,3:12]=Slerp(t,Rotation.from_matrix(x[:,3:12].reshape(-1,3,3)))(u).as_matrix().reshape(-1,9)
    sub[::4]=x
    depth,hits,pairs=collisions(*poses(sub))
    assert pairs==87
    attrs=dict(support=int(contact.sum()),failed=lost.tolist(),air=int(air.sum()),equal_air=np.array_equal(air,z0>.01),
        force=float(F.max()),torque=float(T.max()),duty=float(duty),ballistic=max(ballistic),peak_change=max(map(abs,peaks)),
        min_z=float(z.min()),slip=float(slip[mask].mean()),root_rms=float(np.sqrt(np.mean(np.sum((x[:,:3]-ref[:len(x),:3])**2,axis=1)))),
        sole_rms=float(np.mean((s[...,2].min(-1)-s0[...,2].min(-1))**2)**.5),samples=len(u),collision=float(depth.max()),hits=hits,
        speed=float(np.max(abs(np.diff(x[:,18:49],axis=0))*30/speeds)))
    a=attrs
    flags={'support':not len(lost),'flight':bool(F.max()<=8 and T.max()<=3 and duty<=1 and a['ballistic']<=10),
        'preserve':bool(a['equal_air'] and a['peak_change']<=10 and a['root_rms']<=.1 and a['sole_rms']<=.02),
        'feet':a['min_z']>=-.0001 and a['slip']<=.1,'speed':a['speed']<=1.00001,'collision':a['collision']<=1}
    attrs['issues']=[k for k,v in flags.items() if not v]
    return attrs
def check(args):
    folder,k=args
    try:
        ref,n,v=original(k)
        path=folder/(k+'_9.npy')
        x=pack(np.load(path))
        qa=inspect(x,ref)
        file=folder/(k+'.npz')
        np.savez(file,x=x)
        save(folder/(k+'.json'),dict(id=k,source=v['ref_hash'],hash=digest(file),qa=qa))
        return k,qa['issues'],qa['failed'],[round(qa[t],4) for t in ('force','torque','duty','ballistic','peak_change','min_z','slip','root_rms','sole_rms','collision')],qa['hits']
    except Exception:
        import traceback
        return k,traceback.format_exc()
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(check,[(U/sys.argv[1],k) for k in (sys.argv[2:] or motions())]):print(row,flush=True)
