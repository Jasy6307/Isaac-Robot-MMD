from ground43 import *
from scipy.optimize import linprog
from src.u4_ik import fk
from collections import Counter
def diagnose(P,R,sole):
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
    chain=np.zeros((31,2))
    for j,k in enumerate(feet):
        while k:
            chain[k-1,j]=1
            k=fk.parents[k-1]
    effort=np.array([j['effort'] for j in rig['joints']])
    # Contact force lies in an inscribed 8-ray cone. Each ray coefficient is non-negative.
    a=np.arange(8)*np.pi/4
    mu=rig['material']['dynamicFriction']
    rays=np.column_stack((mu*np.cos(a),mu*np.sin(a),np.ones(8)))
    ok=[]
    for t,points in enumerate(sole[1:-1]):
        side,corner=np.where(points[:,:,2]<=.01)
        if not len(side):
            ok.append(False)
            continue
        arm=(points[side,corner]-P[t+1,0])[:,None,:]
        M=np.cross(arm,rays).reshape(-1,3)
        F=np.tile(rays,(len(side),1))
        coeff=((axes[t]@M.T)-(np.cross(axes[t],lever[t])@F.T))*chain[:,side.repeat(8)]
        b=np.r_[force[t,0],torque[t,0]]
        A=np.column_stack([F,M]).T
        # Necessary screening condition with tolerances 8 N and 3 Nm, no internal contacts.
        eps=np.array([8]*3+[3]*3)
        res=linprog(np.ones(len(F)),np.vstack([A,-A,coeff,-coeff]),
                   np.r_[b+eps,-b+eps,free[t]+effort,-free[t]+effort],method='highs')
        if res.status not in (0,2):
            res=linprog(np.ones(len(F)),np.vstack([A,-A,coeff,-coeff]),
                        np.r_[b+eps,-b+eps,free[t]+effort,-free[t]+effort],method='highs-ipm',
                        options={'presolve':False})
        if res.status not in (0,2):raise RuntimeError(res.message)
        if res.success:
            ok.append(True)
            continue
        def prob(j):
            c=linprog(np.ones(len(F)),np.vstack([A[:j],-A[:j]]),np.r_[b[:j]+eps[:j],-b[:j]+eps[:j]],method='highs')
            return c.success
        z='force' if not prob(3) else 'cop' if not prob(5) else 'yaw' if not prob(6) else 'torque'
        if z=='torque':
            req=np.vstack([A,-A,coeff,-coeff])
            marg=np.r_[b+eps,-b+eps,free[t]+effort,-free[t]+effort]
            trial=linprog(np.r_[np.zeros(len(F)),1],np.column_stack([req,-np.r_[np.zeros(12),np.tile(effort,2)]]),marg,method='highs')
            if trial.success:
                z='joint'+str((np.argmax(abs(free[t]-coeff@trial.x[:-1])/effort)))
        ok.append(z)
        if '--detail' in sys.argv:print(t+1,z,'force',np.round(b[:3]),'yaw',round(b[-1],1),'feet',len(side))
    return ok


if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg.startswith('--'):continue
        a=np.load(root/(arg+'.npz'))
        P,R=pose(a['x'][:-60])
        print(arg,Counter(diagnose(P,R,a['sole'])))
