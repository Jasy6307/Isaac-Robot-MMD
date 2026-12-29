"""Smooth D05 swing acceleration and contact transitions, preserving stance order. CPU only."""
from repair41 import (np,root,read,write,norm,unit,zrot,smooth,shutil,ProcessPoolExecutor,
    digest,solve,update,pose,validate,audit,MotionLibrary,links,feet,geometry)
import sys
from repair42 import source_path, triangulate, dest as base, order
from repair41 import (sp,cols,J,rig,fk,bodies,com_local,Ilocal,g0,masses,dmat,mat,tensor,torch,
    speeds,limits,Rotation,runs,corners,collisions,spsolve,penalty)
def gait(x0,h,orig_h,src,contact,params=(4.,5.,1.25)):
    jerk_scale,over_scale,moment_scale=params
    n=len(x0)
    p0,arm,_=src
    x=x0.copy()
    Pold,Rold=pose(x0)
    ankle=Pold[:,feet]
    c=contact
    hs=np.maximum(.45*h+.55*orig_h,0)
    desired=np.where(c,0,hs)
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
    # Blend original swing with a minimum-jerk trajectory between actual stance points.
    # Interior feet keep their recorded toe clearance. Blend velocities to zero at ground.
    for j in range(2):
        for seg in runs(~c[:,j]):
            a,b=seg[0]-1,seg[-1]+1
            t=(seg-a)/(b-a)
            w=(t**3*(10+t*(-15+6*t)))[:,None,None]
            start,end=target[[a,b],j,:,:2]
            line=start+(end-start)*w
            target[seg,j,:,:2]=.4*target[seg,j,:,:2]+.6*line
    diff=dmat(n,1,15)
    acc=dmat(n,2,15)
    lock=dmat(n,1,24)
    jerk=sp.kron(sp.diags([-1,3,-3,1],np.arange(4),shape=(n-3,n),dtype=float),sp.eye(24),format='csr')
    smoothstep=dmat(n,2,24)
    active=set()
    for step in range(14):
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
            if j==1:
                dg=(feetjac[:,0].mean(1)*(1-t[:,None,None])+feetjac[:,1].mean(1)*t[:,None,None])[1:-1]
                dg[:,2]=0
                dd+=np.cross(cm-dg.transpose(0,2,1)[:,None],f[:,:,None])
            deriv.append(dd.sum(1).transpose(0,2,1))
        M=sum(sp.hstack([sp.csr_matrix((3*(n-2),15*j)),mat(db),sp.csr_matrix((3*(n-2),15*(2-j)))]) for j,db in enumerate(deriv))
        A=[];B=[]
        def ls(a,b,factor):
            scale=np.broadcast_to(factor,b.shape).reshape(-1)
            A.append(a.multiply(scale[:,None]));B.append(-b.reshape(-1)*scale)
        delta=x[:,cols]-initial
        ls(sp.eye(n*15),delta,np.r_[[.8,.8,1.],np.full(12,.11)])
        ls(sp.eye(n*15),np.column_stack([x[:,:3]-p0,delta[:,3:]]),np.r_[[1.5,1.5,2.],np.zeros(12)])
        ls(sp.eye(n*15),delta*0,np.r_[[.6,.6,.6],np.full(12,.08)])
        ls(diff,np.diff(x[:,cols],axis=0),np.r_[[.8,.8,1.],np.full(12,.1)])
        ls(acc,np.diff(x[:,cols],axis=0,n=2),np.r_[[20.,20.,20.],np.full(12,.4)])
        jt=mat(feetjac)
        ls(jt,footpos-target,np.where(contact[:,:,None,None],np.array([.95,.95,22.]),np.array([1.15,1.15,6.])))
        lockscale=np.where(c[1:]&c[:-1],160.,np.where(c[1:]|c[:-1],42.,.1))
        lockz=np.where(c[1:]&c[:-1],42.,np.where(c[1:]|c[:-1],1.,.1))
        ls(lock@jt,np.diff(footpos,axis=0),np.stack([lockscale,lockscale,lockz],axis=-1)[:,:,None])
        ls(smoothstep@jt,np.diff(footpos,axis=0,n=2),np.array([4.,4.,.8]))
        ls(jerk@jt,np.diff(footpos,axis=0,n=3),np.array([jerk_scale,jerk_scale,2.]))
        # Minimize excess swing speed relative to the fastest measured ankle.
        deltafoot=np.diff(footpos,axis=0)
        deltafoot[...,2]=0.
        edge=norm(deltafoot)[...,None]
        over=deltafoot*(1.-3.8/30/np.maximum(edge,1.e-9))
        ls(lock@jt,over,np.where(edge>3.8/30,over_scale,0.)*np.array([1.,1.,0.]))
        ls(M,mom,np.array([1.3,1.6,.25])*moment_scale/g0)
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
        corr=x[:,cols]
        lo=np.column_stack([p0-.055,np.tile(limits[J,0],(n,1))])
        hi=np.column_stack([p0+.055,np.tile(limits[J,1],(n,1))])
        M=a.T@a
        rhs=a.T@b
        dx=spsolve(M,rhs)
        lo=(lo-corr).flatten()
        hi=(hi-corr).flatten()
        for _ in range(8):
            free=(dx>=lo)&(dx<=hi)
            if free.all():break
            dx=dx.clip(lo,hi)
            dx[free]=spsolve(M[free,:][:,free],rhs[free]-M[free,:][:,~free]@dx[~free])
            dx[~free]+=np.sign(dx[~free]-.5*(hi[~free]+lo[~free]))*1e-9
        dx=dx.clip(lo,hi).reshape(n,15)
        tau=.77 if step<5 else .96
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


def transitions(arr):
    s=arr['sole']
    v=norm(np.diff(s[...,:2],axis=0))*30
    z=s[...,2]
    out=dict(max_horizontal_mps=float(v.max()),max_accel_mps2=float(norm(np.diff(s[...,:2],axis=0,n=2)).max()*900),
        frame_pair_max_mps={str(i):float(v[i].max()) for i in (44,56,68)})
    for limit in (.002,.01):
        both=(z[1:]<limit)&(z[:-1]<limit)
        any_end=(z[1:]<limit)|(z[:-1]<limit)
        out[f'corner_{limit:g}m']=dict(both_max=float(v[both].max()),both_mean=float(v[both].mean()),either_max=float(v[any_end].max()))
    return out

def publish():
    dest=root/'U42smooth'
    bank=read(base/'manifest.json')
    assert list(bank)==order
    comparison=read(base/'comparison.json')
    cfg=read(base/'library/library.json')
    key='D05'
    m=read(base/(key+'.json'))
    prev42=dict(np.load(base/'D05.npz'))
    arr=prev42.copy()
    x0=arr['x'][:-60].astype(float)
    src=triangulate(dict(m,key=key))
    c=arr['contact'][:-60].copy()
    # Right toe remains under the ankle chain until the source transfer at 44→45.
    c[44]=[False,True]
    x=gait(x0,arr['adjusted_heights'],arr['heights'],src,c)
    update(arr,m['qa'],src,x)
    rec=dict(before=transitions(prev42),after=transitions(arr),
        source_sha256=digest(base/'D05.npz'),source='U42refs/D05.npz',frame_pairs='zero-based i to i+1, both feet, all corners')
    print(rec,m['qa'])
    assert not m['qa']['warnings'] and m['qa']['id_feasible']==1
    assert rec['after']['corner_0.01m']['both_max']<.1 and rec['after']['corner_0.002m']['either_max']<.1
    assert np.array_equal(arr['x'][:,3:12],prev42['x'][:,3:12])
    prev=dict(np.load(root/'U41blind'/'D05.npz'))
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
    comparison[key].update(after=m['qa'],changes=changes)
    dest.mkdir(exist_ok=False)
    lib=dest/'library'
    lib.mkdir()
    np.savez(dest/'D05.npz',**arr)
    m['ref_hash']=digest(dest/'D05.npz')
    bank[key]=m
    write(dest/'D05.json',m)
    write(dest/'transition.json',rec)
    for k in order:
        if k!=key:
            for suffix in ['.json','.npz']:
                f=k+suffix
                shutil.copyfile(base/f,dest/f)
                assert digest(base/f)==digest(dest/f)
    item=next(a for a in cfg['clips'] if a['id']==key)
    item['qa']=m['qa']
    for fn,k in [('states.npy','x'),('contacts.npy','contact')]:
        values=np.load(base/'library'/fn)
        values[item['offset']:item['offset']+item['frames']]=arr[k]
        np.save(lib/fn,values)
        cfg['files'][fn]=digest(lib/fn)
    write(lib/'library.json',cfg)
    db=MotionLibrary(lib)
    for k in order:
        a,b=db.get(k)
        d=np.load(dest/(k+'.npz'))
        assert np.array_equal(a,d['x']) and np.array_equal(b,d['contact'])
        assert digest(dest/(k+'.npz'))==bank[k]['ref_hash']
    write(dest/'comparison.json',comparison)
    write(dest/'manifest.json',bank)
    for name in ['manifest.json','library/library.json','comparison.json','transition.json']:
        print(name,digest(dest/name))

if __name__=='__main__':publish()
