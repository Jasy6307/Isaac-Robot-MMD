"""Offline centroidal wrench and motor-load estimates for a sampled floating-base motion."""
from dataclasses import dataclass

import clarabel
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdPhysics

from ..motion.robot_fk import robot_fk, sole_collision_spheres
from ..retarget.upper_body_ik import read_joints
from .smoothing import FEET


def solve_qp(hessian, linear, equality, target, inequality, upper):
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    cones = [clarabel.ZeroConeT(len(target)), clarabel.NonnegativeConeT(len(upper))]
    solver = clarabel.DefaultSolver(sparse.triu(hessian, format="csc"), linear,
        sparse.vstack([equality, inequality], format="csc"), np.r_[target, upper], cones, settings)
    result = solver.solve()
    if str(result.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(f"Balance QP failed: {result.status}")
    return np.asarray(result.x)


def cross_matrix(v):
    return np.cross(np.broadcast_to(np.eye(3), v.shape + (3,)), v[..., None, :])


def block(values):
    n, rows, cols = values.shape
    return sparse.bsr_matrix((values, np.arange(n), np.arange(n+1)),
                             shape=(n*rows, n*cols)).tocsr()


@dataclass
class State:
    com: np.ndarray
    points: np.ndarray
    active: np.ndarray
    force: np.ndarray
    moment: np.ndarray
    torque: np.ndarray
    leverage: np.ndarray
    cop: np.ndarray
    miss: np.ndarray
    linear_momentum: np.ndarray
    angular_momentum: np.ndarray


class Dynamics:
    def __init__(self, robot, friction=.65):
        self.robot = robot
        self.friction = friction
        stage = Usd.Stage.Open(str(robot))
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.links = [p.GetName() for p in bodies]
        self.mass = np.array([p.GetAttribute("physics:mass").Get() for p in bodies])
        self.offset = np.array([list(p.GetAttribute("physics:centerOfMass").Get()) for p in bodies])
        self.inertia = []
        for body in bodies:
            quat = body.GetAttribute("physics:principalAxes").Get()
            axes = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
            self.inertia.append(axes @ np.diag(body.GetAttribute("physics:diagonalInertia").Get()) @ axes.T)
        if not (0 < friction and np.all(self.mass > 0) and np.isfinite(self.inertia).all()
                and np.isfinite(self.offset).all()):
            raise ValueError("Invalid mass, inertia or friction")
        self.weight = self.mass.sum()*9.81
        self.spheres, radii = sole_collision_spheres(stage, FEET)
        if not np.allclose(radii, .005):
            raise ValueError("Expected G1 sole spheres of radius 5 mm")
        joints = read_joints(robot)
        parents = {j.child:j.parent for j in joints}
        def chain(link):
            while link in parents:
                yield link
                link = parents[link]
        self.motors = [j for j in joints if j.axis is not None and
                       any(k in j.name for k in ("hip_", "knee_", "ankle_", "waist_"))]
        self.tree = np.array([[j.child in chain(link) for link in self.links] for j in self.motors])
        limits = {p.GetName():p.GetAttribute("drive:angular:physics:maxForce").Get()
                  for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
        self.limits = np.array([limits[j.name] for j in self.motors],float)
        if not np.all(np.isfinite(self.limits) & (self.limits>0)):
            raise ValueError("Missing motor effort limits")

    def evaluate(self, motion, stance):
        rot, pos = robot_fk(self.robot, motion.names, motion.q)
        root = motion.root_rot
        world = root[:,None] @ np.stack([rot[k] for k in self.links],1)
        centers = motion.root_pos[:,None] + np.einsum("tij,tnj->tni",root,
                    np.stack([pos[k] for k in self.links],1)) + np.einsum("tnij,nj->tni",world,self.offset)
        com = np.average(centers, weights=self.mass,axis=1)
        def diff(x):
            return np.gradient(x,axis=0)*motion.fps
        def smooth(x):
            return gaussian_filter1d(x, motion.fps*.067, axis=0)
        spin = diff(world) @ world.swapaxes(-1,-2)
        omega = .5*(spin-spin.swapaxes(-1,-2))[:,:,[2,0,1],[1,2,0]]
        momentum = (world @ self.inertia @ world.swapaxes(-1,-2) @ omega[...,None])[...,0]
        forces = (diff(diff(centers)) + [0,0,9.81])*self.mass[None,:,None]
        moments = np.cross(centers-com[:,None],forces) + diff(momentum)
        force, moment = smooth(forces.sum(1)), smooth(moments.sum(1))
        points = np.stack([motion.root_pos[:,None]+np.einsum("tij,tkj->tki",root,
                  pos[k][:,None]+self.spheres[i]@rot[k].swapaxes(-1,-2)) for i,k in enumerate(FEET)],1)
        heights = points[:,:,:,2]
        active = stance[:,:,None] & (heights <= heights.min(2,keepdims=True)+.003)
        points = points.reshape(len(com),8,3)
        points[:,:,2] = 0.
        active = active.reshape(len(com),8)
        torque, leverage = [], []
        for joint, mask in zip(self.motors,self.tree):
            origin = motion.root_pos + np.einsum("tij,tj->ti",root,pos[joint.parent]+rot[joint.parent]@joint.p0)
            axis = root @ rot[joint.parent] @ joint.r0 @ joint.axis
            load = moments[:,mask].sum(1) + np.cross(com-origin,forces[:,mask].sum(1))
            torque.append(smooth(np.sum(load*axis,1)))
            below = np.repeat([mask[self.links.index(k)] for k in FEET],4)
            leverage.append(np.cross(axis[:,None],points-origin[:,None])*below[None,:,None])
        total = moment + np.cross(com,force)
        cop = np.column_stack([-total[:,1],total[:,0]])/np.maximum(force[:,2,None],.1*self.weight)
        # Distance to the convex support hull, including degenerate toe/edge support.
        miss = np.zeros_like(cop)
        from scipy.spatial import ConvexHull
        for i in np.flatnonzero(stance.any(1)):
            vertices = points[i,active[i],:2]
            if len(vertices)>2 and np.linalg.matrix_rank(vertices-vertices[0])==2:
                hull = ConvexHull(vertices)
                if np.max(hull.equations[:,:2]@cop[i]+hull.equations[:,2])<=0:
                    continue
                vertices = vertices[hull.vertices]
            edges = np.roll(vertices,-1,axis=0)-vertices
            alpha = ((cop[i]-vertices)*edges).sum(1)/np.maximum((edges**2).sum(1),1e-12)
            gaps = vertices + edges*alpha.clip(0,1)[:,None]-cop[i]
            miss[i] = gaps[np.argmin((gaps**2).sum(1))]
        linear = diff(centers) * self.mass[None,:,None]
        angular = momentum + np.cross(centers-com[:,None], linear)
        return State(com,points,active,force,moment,np.stack(torque,1),np.stack(leverage,1),cop,miss,
                     linear.sum(axis=1), angular.sum(axis=1))

    def loads(self, state, *, return_feedback=False, normal_loads=None):
        """Optionally return each foot's fitted normal load in body weights."""
        if normal_loads is not None:
            if normal_loads.shape != (len(state.active), 2) or state.active.shape[1] != 8:
                raise ValueError("Expected four contact points per foot")
            normal_loads.fill(0)
        # Contact forces normalized by weight. Inscribed octagonal Coulomb cone.
        angles = np.arange(8)*np.pi/4
        cone = np.column_stack([np.cos(angles),np.sin(angles),
                                np.full(8,-self.friction*np.cos(np.pi/8))])
        output = []
        corrections = np.zeros_like(state.miss)
        for i, mask in enumerate(state.active):
            arms = state.points[i,mask]-state.com[i]
            wrench = np.r_[state.force[i],state.moment[i]]/self.weight
            torque = state.torque[i]/self.limits
            if len(arms):
                mapping = np.vstack([np.tile(np.eye(3),len(arms)),np.hstack(cross_matrix(arms))])
                leverage = state.leverage[i][:,mask].reshape(len(torque),-1)*self.weight/self.limits[:,None]
                # Prefer feasible internal load sharing, then minimum residual wrench.
                count = mapping.shape[1]
                matrix = sparse.csr_matrix(mapping)
                cone_rows = sparse.kron(sparse.eye(len(arms)),cone)
                constraints = sparse.vstack([cone_rows,leverage,-leverage])
                bounds = np.r_[np.zeros(cone_rows.shape[0]),1+torque,1-torque]
                try:
                    x = solve_qp(matrix.T@matrix+sparse.eye(count)*1e-7,-mapping.T@wrench,
                                 sparse.csr_matrix((0,count)),np.empty(0),constraints,bounds)
                except RuntimeError:
                    x = solve_qp(matrix.T@matrix+sparse.eye(count)*1e-7,-mapping.T@wrench,
                                 sparse.csr_matrix((0,count)),np.empty(0),cone_rows,np.zeros(cone_rows.shape[0]))
                # Feed the feasible pressure point back into the next IK iteration.
                vertical = x[2::3]
                if normal_loads is not None:
                    normal_loads[i] = np.bincount(np.flatnonzero(mask)//4,
                                                  weights=vertical.clip(min=0), minlength=2)
                if vertical.sum() > .1:
                    cop = np.average(state.points[i,mask,:2], weights=vertical, axis=0)
                    corrections[i] = cop-state.cop[i]
                else:
                    corrections[i] = state.miss[i]
                wrench -= mapping@x
                torque -= leverage@x
            output.append([np.linalg.norm(wrench[:3]),np.linalg.norm(wrench[3:]),np.max(np.abs(torque))])
        if return_feedback:
            return np.array(output), corrections
        return np.array(output)

