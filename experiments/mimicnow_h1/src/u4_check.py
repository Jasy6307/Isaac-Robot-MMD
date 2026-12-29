"""Framewise collision primitives and constrained inverse dynamics for H1 references."""
import fcl
import numpy as np
from itertools import combinations
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from .u4_ik import rig,fk,tensor,feet,norm
from .motion_library import geometry

def collisions(P,R):
    C=np.asarray(rig['usd_to_h1'])
    labels=[]
    objects=[]
    for j,name in enumerate(fk.names):
        for c in rig['bodies'][name]['colliders']:
            if c['kind']=='Cube':
                g=fcl.Box(*c['dims_usd']);ori=C
            else:
                assert c['kind']=='Capsule' and c['axis']=='Z'
                g=fcl.Capsule(c['radius'],c['height'])
                ori=C@np.array(c['usd_local_matrix'])[:3,:3]
            off=C@np.array(c['usd_local_matrix'])[:3,3]
            labels.append(name)
            objects.append((fcl.CollisionObject(g),R[:,j]@ori,P[:,j]+R[:,j]@off))
    ignore={tuple(sorted(pair)) for pair in rig['filtered_pairs']}
    pairs=[(i,j) for i,j in combinations(range(len(objects)),2) if tuple(sorted((labels[i],labels[j]))) not in ignore]
    req=fcl.CollisionRequest(num_max_contacts=1,enable_contact=True)
    depth=np.zeros(len(P))
    hits={}
    for t in range(len(P)):
        for obj,rot,pos in objects:obj.setTransform(fcl.Transform(rot[t],pos[t]))
        for i,j in pairs:
            res=fcl.CollisionResult()
            if fcl.collide(objects[i][0],objects[j][0],req,res):
                mm=max(ct.penetration_depth for ct in res.contacts)*1000
                name=labels[i]+'/'+labels[j]
                hits[name]=max(hits.get(name,0),mm)
                depth[t]=max(depth[t],mm)
    return depth,hits,len(pairs)

def dynamics(P,R,sole):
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
        ok.append(res.success)
    return np.array(ok)

def audit(arr,qa):
    n=len(arr['x'])-60
    x=arr['x'][:n]
    P,R,*_=fk(*[tensor(u) for u in (x[:,:3],x[:,3:12].reshape(-1,3,3),x[:,12:15],x[:,15:18],x[:,18:49],x[:,49:])])
    P,R=P.numpy(),R.numpy()
    _,_,sole,com=geometry(x)
    z=sole[...,2].min(-1)
    slip=norm(np.diff(sole[...,:2],axis=0))*30
    mask=(sole[1:,:,:,2]<.01)&(sole[:-1,:,:,2]<.01)
    gap=[]
    for j,s in enumerate(sole):
        pts=s[z[j]<.01,:,:2].reshape(-1,2)
        if len(pts):
            eq=ConvexHull(pts).equations
            gap.append(max(0,float((eq[:,:2]@com[j,:2]+eq[:,2]).max())))
    assert gap and mask.any()
    depth,hits,count=collisions(P,R)
    dyn=dynamics(P,R,sole)
    qa.update(sole_rms_cm=float(np.sqrt(np.mean((z-arr['heights'])**2))*100),
        slip_mps=float(slip[mask].mean()),com_out_cm=max(gap)*100,
        airborne=int((z.min(1)>.01).sum()),collision_frames=int((depth>1).sum()),max_depth_mm=float(depth.max()),
        pairs=hits,pair_count=count,id_feasible=float(dyn.mean()),id_frames=len(dyn))
    warnings=[]
    for flag,name in [(qa['collision_frames']>0,'碰撞'),(qa['slip_mps']>.1,'滑移'),
                      (qa['sole_rms_cm']>2,'足高'),(qa['id_feasible']<.8,'动力学'),
                      (qa['wrist_rms_cm']>8,'腕部误差'),(qa['root_shift_cm']>10,'根偏移')]:
        if flag:warnings.append(name)
    qa['warnings']=warnings
    arr.update(id_ok=dyn,collision_mm=depth,sole=sole,com=com)
