"""Linearized full-body Newton-Euler balance in the U4.3 contact SQP.
Ray forces are in body weights. The post-fit LP is evaluated independently.
"""
import numpy as np
import scipy.sparse as sp
from repair41 import (J,rig,feet,masses,g0)
import clarabel

def blocks(a):
    n,h,w=a.shape
    return sp.bsr_matrix((a,np.arange(n),np.arange(n+1)),shape=(n*h,n*w)).tocsr()
def band(d):
    m=d[0].shape[0]*d[0].shape[1]
    return sum(sp.hstack([sp.csr_matrix((m,j*15)),blocks(a),sp.csr_matrix((m,(2-j)*15))]) for j,a in enumerate(d))

class WrenchFit:
    def __init__(self,contact,target,chain,settings,checked=J,air_weight=1.):
        self.count=n=len(contact)-2
        self.settings=settings
        self.stance=c=(contact[1:-1,:,None] & (target[1:-1,...,2]<.007)).reshape(n,8)
        assert np.array_equal(c.any(1),contact[1:-1].any(1))
        # Four rays per corner inscribed in the original eight-ray cone,
        # reserving a friction margin for physical tracking.
        mu=rig['material']['dynamicFriction']*.88
        a=np.arange(4)*np.pi/2+np.pi/4
        self.rays=rays=np.tile(np.column_stack([mu*np.cos(a),mu*np.sin(a),np.ones(4)]),(8,1))
        self.active=c.repeat(4,axis=1).ravel()
        self.nvar=int(self.active.sum())
        self.chain=chain
        self.ancestors=chain[np.repeat(feet,16)].T
        self.corner_force=np.zeros((n,8,3))
        self.corner_force[:,:,2]=c/c.sum(1,keepdims=True).clip(1)
        self.effort=np.tile(np.array([rig['joints'][j]['effort'] for j in checked])/g0,n)
        self.air_weight=air_weight
        self.contact_matrix=blocks(np.broadcast_to(np.eye(2).repeat(16,axis=1),(n,2,32)))[:,self.active]

    def step(self,normal,rhs,G,h,centers,f,torque,axes,anchors,footpos,jaccom,feetjac,angjac,I,pelvis,tau,phase):
        """Jointly solve pose increments, unilateral reaction forces, soft leg effort bounds."""
        n=self.count
        rays=self.rays
        center=centers[1:-1]-pelvis[1:-1,None]
        rfoot=footpos[1:-1].reshape(n,8,3)-pelvis[1:-1,None]
        rjoint=anchors[1:-1]-pelvis[1:-1,None]
        axis=axes[1:-1]
        chain=self.chain
        ff=f/g0
        mm=torque/g0+np.cross(center,ff)
        freeF=np.einsum('bj,tbd->tjd',chain,ff)
        freeM=np.einsum('bj,tbd->tjd',chain,mm)-np.cross(rjoint,freeF)
        load=(axis*freeM).sum(2)
        curr=np.concatenate([ff.sum(1),mm.sum(1)],1)
        # Corner reaction wrench and the corresponding joint moment arms.
        fr=np.broadcast_to(rays,(n,32,3))
        rm=np.cross(rfoot.repeat(4,axis=1),rays)
        Q=blocks(np.concatenate([fr,rm],axis=2).transpose(0,2,1))[:,self.active]
        T=blocks(((axis@rm.transpose(0,2,1))-(np.cross(axis,rjoint)@rays.T))*self.ancestors)[:,self.active]
        df=[];dl=[]
        for j,b in enumerate([1,-2,1]):
            cm=jaccom[j:j+n].transpose(0,1,3,2)
            force=cm*(900.*b/g0*masses[None,:,None,None])
            moment=np.cross(center[:,:,None],force)+(angjac[j:j+n]@I[1:-1])*(900.*b/g0)
            if j==1:
                moment+=np.cross(cm,ff[:,:,None])
                act=feetjac[1:-1].reshape(n,8,3,15).transpose(0,1,3,2)
                rx=np.cross(act,self.corner_force[:,:,None])
                moment[:,feet[0]]-=rx[:,:4].sum(1)
                moment[:,feet[1]]-=rx[:,4:].sum(1)
            df.append(np.concatenate((force.sum(1),moment.sum(1)),axis=-1).transpose(0,2,1))
            byjoint=np.einsum('bj,tbkd->tjkd',chain,moment)-np.cross(rjoint[:,:,None],np.einsum('bj,tbkd->tjkd',chain,force))
            dl.append(np.einsum('tjd,tjkd->tjk',axis,byjoint))
        A=band(df)
        L=band(dl)
        # Separate force and moment residuals avoid treating yaw as optional.
        W=np.array([14,14,14,100,100,70])*phase
        weights=np.where(self.stance.any(1,keepdims=True),1.,self.air_weight)*W
        R=sp.hstack([A,-Q],format='csr').multiply(weights.ravel()[:,None])
        cost=sp.block_diag((normal,.025*sp.eye(self.nvar)),format='csc')+R.T@R
        grad=np.r_[-rhs,np.zeros(self.nvar)]+R.T@(curr*weights).ravel()
        S=self.contact_matrix
        rate=sp.kron(sp.diags([-1.,1.],[0,1],shape=(n-1,n)),sp.eye(2),format='csr')@S
        fac=rate*.09
        cost+=sp.block_diag((sp.csr_matrix(normal.shape),fac.T@fac))
        # One non-negative slack per joint/frame. A single high-effort segment
        # cannot make the entire linearization infeasible.
        lim=.91*self.effort
        leg=sp.hstack([L,-T])
        count=len(lim)
        H=sp.block_diag((cost,sp.eye(count)*(32.*phase)**2),format='csc')
        grad=np.r_[grad,np.zeros(count)]
        primary=sp.block_diag((G,-sp.eye(self.nvar),-sp.eye(count)),format='csr')
        matrix=sp.vstack([primary,sp.hstack([leg,-sp.eye(count)]),sp.hstack([-leg,-sp.eye(count)])],format='csc')
        bounds=np.r_[h,np.zeros(self.nvar+count),lim-load.ravel(),lim+load.ravel()]
        sol=clarabel.DefaultSolver(sp.triu(H,format='csc'),grad,matrix,bounds,[clarabel.NonnegativeConeT(len(bounds))],self.settings).solve()
        if str(sol.status) not in ('Solved','AlmostSolved'):raise RuntimeError(str(sol.status))
        z=np.asarray(sol.x)
        dist=np.zeros(self.active.shape)
        dist[self.active]=z[normal.shape[0]:-count]
        new=(dist.reshape(n,32,1)*fr).reshape(n,8,4,3).sum(2)
        self.corner_force+=tau*(new-self.corner_force)
        return z[:normal.shape[0]].reshape(n+2,15)
