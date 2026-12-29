"""U4.3 contact projection. Uses the U4.2 sparse FK/wrench Jacobian with variable support and rolling feet."""
from repair41 import (np,root,read,write,norm,unit,zrot,smooth,shutil,ProcessPoolExecutor,
    digest,solve,update,pose,validate,audit,MotionLibrary,links,feet,geometry)
import sys
from repair41 import (sp,cols,J,rig,fk,bodies,com_local,Ilocal,g0,masses,dmat,mat,tensor,torch,
    speeds,limits,Rotation,runs,corners,collisions,spsolve,penalty)
def project(x0,p0,contact,target,flight,*,replan=False,turn=False,moment=1.8,lock_xy=145.,tol=.054,cycles=17,vel_weight=1.0,tip=False,robust=False,knee=.045,step_scale=.84,enhance=0,polish=0,
            clearance_pairs=(),hold_tail=False,ground_weight=29.,
            foot_gap=.006,gap_weight=18.,pair_weight=14.,waist_limits=False,air_weight=1.,knee_step=None):
    n=len(x0)
    x=x0.copy()
    c=contact
    initial=x0[:,cols].copy()
    if robust:
        # Keep an anterior knee branch through the near-straight configurations.
        for j in (26,39):x[:,j]=np.maximum(x[:,j],knee)
        x[:,:3]=np.clip(x[:,:3],p0-tol,p0+tol)
        lower_q=limits[J,0].copy()
        lower_q[[3,9]]=knee
        x[:,cols[3:]]=np.clip(x[:,cols[3:]],lower_q,limits[J,1])
    chain=np.zeros((len(bodies),len(J)))
    for i in range(len(bodies)):
        b=i
        while b:
            chain[i,J==b-1]=1
            b=fk.parents[b-1]
    front=unit(target[:,:,2]-target[:,:,0])
    roll=target[:,:,:2,2].mean(-1)-target[:,:,2:,2].mean(-1)
    # Target pressure centers move toward the front edge on toe support.
    cop=(.5+np.clip((roll-.006)*50.,0,.5))
    cop=np.where(cop>.7,1.,cop)
    end_speed=norm(np.diff(p0[-5:,:2],axis=0)*30).mean()
    dynamic_seam=end_speed>.28 and not flight[-1]
    v_des=np.diff(p0,axis=0)
    # The reference after the last pose is a stationary hold, so reduce
    # terminal speed smoothly, keeping native frame count and the source path.
    if dynamic_seam:
        v_des=v_des.copy()
        v_des[-6:]*=np.linspace(1.,.1,6)[:,None]
    fast=norm(np.gradient(p0[:,:2],axis=0))*30>1.55
    fast=fast|flight
    diff=dmat(n,1,15)
    if robust:
        import clarabel
        settings=clarabel.DefaultSettings()
        settings.verbose=False
        settings.max_threads=1
        settings.direct_solve_method='qdldl'
        settings.tol_gap_abs=2.e-6
        settings.tol_gap_rel=2.e-6
        settings.tol_feas=1.e-7
        settings.max_iter=80
        speed_rows=diff[np.arange(diff.shape[0])%15>=3]
        H=sp.vstack([sp.eye(n*15),speed_rows],format='csc')
        if hold_tail:
            # The last sample is a duplicate used for zero-speed hold boundary dynamics.
            assert np.array_equal(x0[-2],x0[-1])
            H=sp.vstack([H,diff[-15:]],format='csc')
        bounds_op=sp.vstack((H,-H),format='csc')
        speed_limit=np.tile(speeds[J]*.984/30,n-1)
        if knee_step is not None:
            # Slow the bend near take-off and landing to bound subframe sole dips.
            for j in (3,9):
                speed_limit[j::12]=np.minimum(speed_limit[j::12],knee_step)
        lo_abs=np.r_[np.column_stack([p0-tol,np.tile(lower_q,(n,1))]).ravel(),-speed_limit]
        hi_abs=np.r_[np.column_stack([p0+tol,np.tile(limits[J,1],(n,1))]).ravel(),speed_limit]
        if hold_tail:
            lo_abs=np.r_[lo_abs,np.full(15,-1e-7)]
            hi_abs=np.r_[hi_abs,np.full(15,1e-7)]
    acc=dmat(n,2,15)
    lock=dmat(n,1,24)
    jerk=sp.kron(sp.diags([-1,3,-3,1],np.arange(4),shape=(n-3,n),dtype=float),sp.eye(24),format='csr')
    smoothstep=dmat(n,2,24)
    active=set(clearance_pairs)
    if polish:
        from wrench43 import WrenchFit
        checked=np.r_[J,0:3] if waist_limits else J
        effort_chain=chain
        if waist_limits:
            effort_chain=np.zeros((len(bodies),len(checked)))
            for i in range(len(bodies)):
                b=i
                while b:
                    effort_chain[i,checked==b-1]=1
                    b=fk.parents[b-1]
        balance=WrenchFit(c,target,effort_chain,settings,checked,air_weight)
    for step in range(cycles+polish):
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
        fp=footpos[:,:,:2].mean(2)*(1-cop[...,None])+footpos[:,:,2:].mean(2)*cop[...,None]
        fp[:,:,2]=0
        cp=fp.copy()
        cp-=(.018*(cop<.6))[:,:,None]*front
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
                fj=feetjac[:,:,:2].mean(2)*(1-cop[...,None,None])+feetjac[:,:,2:].mean(2)*cop[...,None,None]
                dg=(fj[:,0]*(1-t[:,None,None])+fj[:,1]*t[:,None,None])[1:-1]
                dg[:,2]=0
                dd+=np.cross(cm-dg.transpose(0,2,1)[:,None],f[:,:,None])
            deriv.append(dd.sum(1).transpose(0,2,1))
        M=sum(sp.hstack([sp.csr_matrix((3*(n-2),15*j)),mat(db),sp.csr_matrix((3*(n-2),15*(2-j)))]) for j,db in enumerate(deriv))
        A=[];B=[]
        def ls(a,b,factor):
            scale=np.broadcast_to(factor,b.shape).reshape(-1)
            A.append(a.multiply(scale[:,None]));B.append(-b.reshape(-1)*scale)
        delta=x[:,cols]-initial
        ls(sp.eye(n*15),delta,np.r_[[.65,.65,.75],np.full(12,.032 if replan else .094)])
        ls(sp.eye(n*15),np.column_stack([x[:,:3]-p0,delta[:,3:]]),np.r_[[1.5,1.5,2.],np.zeros(12)])
        ls(sp.eye(n*15),delta*0,np.r_[[.6,.6,.6],np.full(12,.08)])
        ls(diff,np.diff(x[:,cols],axis=0),np.r_[[.8,.8,1.],np.full(12,.1)])
        ls(acc,np.diff(x[:,cols],axis=0,n=2),np.r_[[11.,11.,9.],np.full(12,.5)])
        ls(diff,np.column_stack((np.diff(x[:,:3],axis=0)-v_des,np.zeros((n-1,12)))),np.r_[[2.,2.,.4],np.zeros(12)]*vel_weight)
        if dynamic_seam:
            ls(diff[-15:],np.diff(x[:,cols],axis=0)[-1:],np.r_[[16.,16.,4.],np.full(12,.3)])
        if flight.any():
            # Match ballistic CoM while unsupported. No fictitious support torque.
            dcom=np.einsum('nbij,b->nij',jaccom,masses/masses.sum())
            fmask=flight[1:-1]
            ls(dmat(n,2,3)@mat(dcom),np.diff(center,n=2,axis=0)+[0.,0.,9.81/900],fmask[:,None]*65.)
        jt=mat(feetjac)
        horizontal=1.95 if replan else .96
        lock_ramp=min(1.,.025*1.70**step) if robust else (1 if not replan else min(1.,.015*2**step))
        if robust:
            # Smooth COM acceleration through toe transitions and avoid drifting into end stops.
            dcom=np.einsum('nbij,b->nij',jaccom,masses/masses.sum())
            g2=dmat(n,2,3)@mat(dcom)
            ls(g2,np.diff(center,n=2,axis=0),np.where(flight[1:-1,None],0.,np.array([2.,2.,10.])))
            if dynamic_seam:
                ls(dmat(n,1,3)[-3:]@mat(dcom),center[-1:]-center[-2:-1],20.)
            ls(sp.eye(n*15),delta*0,np.r_[[2.,2.,2.],np.full(12,.28)])
            ls(acc,np.diff(x[:,cols],axis=0,n=2),np.r_[[7.,7.,10.],np.full(12,1.2)])
        ls(jt,footpos-target,np.where(contact[:,:,None,None],np.array([horizontal,horizontal,ground_weight]),np.array([horizontal,horizontal,6.4])))
        # Keep moving feet clear of the surface, particularly at toe-off.
        under=np.minimum(footpos[...,2]-np.minimum(.016,target[...,2]),0.)
        ls(jt,np.stack([0*under,0*under,under],axis=-1),np.where((under<0)[...,None],16.,0.))
        ls(jt,np.stack([0*under,0*under,np.minimum(0,footpos[...,2])],-1),np.where((footpos[...,2]<0)[...,None],85.,0.))
        if enhance:
            # The first/last swing samples must have clearance before translating.
            hguard=np.where(c[:,:,None],0.,.020)
            deficit=footpos[...,2]-hguard
            ls(jt,np.stack([0*under,0*under,deficit],-1),np.where((deficit<.002)&(~c[:,:,None]),80.,0.)[...,None])
            # Penalize high-frequency normal-load variation from sharp crouches.
            delta2=np.diff(center,n=2,axis=0)
            ls(g2,delta2,np.where(flight[1:-1,None],0.,np.array([12.,12.,23.])))
            if dynamic_seam:
                ls(dmat(n,1,3)[-3:]@mat(dcom),center[-1:]-center[-2:-1],enhance)
                ls(diff[-15:],np.diff(x[:,cols],axis=0)[-1:],np.r_[[enhance,enhance,20.],np.full(12,2.)])
                # Settle the COM over the last two supporting footprints.
                dxend=center[-1]-cp[-1].mean(0)
                jacend=mat((dcom[-1:] - feetjac[-1:].mean((1,2))))
                ls(sp.hstack([sp.csr_matrix((3,15*(n-1))),jacend]),dxend,np.array([5.,5.,0.]))
        adjacent=(c[1:]&c[:-1])
        touch=(c[1:]|c[:-1])
        shift=fast[1:]|fast[:-1]
        lockscale=np.where(adjacent,lock_xy,np.where(touch,np.where(shift[:,None],3.,16.),.1))*lock_ramp
        lockz=np.where(c[1:]&c[:-1],42.,np.where(c[1:]|c[:-1],1.,.1))
        ls(lock@jt,np.diff(footpos,axis=0),np.stack([lockscale,lockscale,lockz],axis=-1)[:,:,None])
        ls(smoothstep@jt,np.diff(footpos,axis=0,n=2),np.array([2.75,2.75,.8]))
        ls(jerk@jt,np.diff(footpos,axis=0,n=3),np.array([2.5,2.5,1.8]))
        # Minimize excess swing speed relative to the fastest measured ankle.
        deltafoot=np.diff(footpos,axis=0)
        deltafoot[...,2]=0.
        edge=norm(deltafoot)[...,None]
        cap=np.where(shift[:,None,None,None],6.0,4.5)/30
        over=deltafoot*(1.-cap/np.maximum(edge,1.e-9))
        ls(lock@jt,over,np.where(edge>cap,2.4,0.)*np.array([1.,1.,0.]))
        ls(M,mom,np.array([1.3,1.6,.32])*moment/g0*lock_ramp*np.where(flight[1:-1,None],.15,1.))
        # Linearized contact response near the stance limits of the feet.
        lat=R[:,0,:,1]
        lateral=(footpos*lat[:,None,None,:]).sum(-1)
        gap=lateral[:,0,:,None]-lateral[:,1,None,:]
        dz=np.einsum('nfkij,ni->nfkj',feetjac,lat)
        Afoot=dz[:,0,:,None,:]-dz[:,1,None,:,:]
        ls(mat(Afoot),gap-foot_gap,np.where(gap<foot_gap+.003,gap_weight,0.))
        if step in (4,9,cycles-3,cycles+polish-5):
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
                ls(mat(np.pad(a/length[:,None],((0,0),(3,0)))),length*.6,pair_weight)
        a=sp.vstack(A,format='csr')
        b=np.concatenate(B)
        corr=x[:,cols]
        lo=np.column_stack([p0-tol,np.tile(limits[J,0],(n,1))])
        hi=np.column_stack([p0+tol,np.tile(limits[J,1],(n,1))])
        M=a.T@a
        rhs=a.T@b
        if robust:
            ax=H@corr.ravel()
            bnd=np.r_[hi_abs-ax,ax-lo_abs]
            if step>=cycles:
                tau=.72
                load_axes=(R[:,checked+1]@fk.axes.numpy()[checked,:,None])[...,0]
                dx=balance.step(M,rhs,bounds_op,bnd,centers,f,torque,load_axes,P[:,checked+1],footpos,jaccom,feetjac,angjac,I,x[:,:3],tau,min(1.,.25*1.5**(step-cycles)))
                step_length=min(tau,.10/np.maximum(.001,np.max(abs(dx[:,3:]))))
                x[:,cols]+=step_length*dx
                continue
            qp=clarabel.DefaultSolver(sp.triu(M,format='csc'),-rhs,bounds_op,bnd,[clarabel.NonnegativeConeT(len(bnd))],settings)
            result=qp.solve()
            if str(result.status) not in ('Solved','AlmostSolved'):raise RuntimeError(str(result.status))
            dx=np.asarray(result.x).reshape(n,15)
            tau=min(step_scale,.20/max(.001,np.max(np.abs(dx[:,3:]))))
            if step>=cycles-4:tau=min(.96,step_scale+.10)
            x[:,cols]+=tau*dx
            continue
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
        tau=.62 if step<5 else .88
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
