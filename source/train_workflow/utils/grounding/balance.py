"""Windowed balance correction, preserving the source foot schedule and choreography."""
from dataclasses import replace
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, label
from scipy.spatial.transform import Rotation
from .balance_dynamics import Dynamics, block, cross_matrix, solve_qp
from .contact import robot_sole_vertices
from .motion import read_motion, write_motion, sha256
from .smoothing import FEET, sampled_values, sample_brackets
from ..motion.robot_fk import robot_fk
from ..motion.joint_constraints import validate_joint_positions
from ..retarget.upper_body_ik import read_joints


def series(n, order):
    return sparse.diags(np.diff(np.eye(order+1),n=order,axis=0)[0],range(order+1),
                        shape=(n-order,n),format="csr")


def soles(motion, robot, meshes, quarter=False):
    from scipy.spatial.transform import Slerp
    q, base, root = motion.q, motion.root_rot, motion.root_pos
    if quarter:
        times = sample_brackets(len(q))[0]
        base = Slerp(np.arange(len(q)), Rotation.from_matrix(base))(times).as_matrix()
        root, q = sampled_values(root), sampled_values(q)
    rotations, positions = robot_fk(robot, motion.names, q, links=FEET)
    result = []
    for foot, mesh in zip(FEET, meshes):
        vertical = np.einsum("ti,tij->tj",base[:,2],rotations[foot])
        result.append(root[:,2]+(base[:,2]*positions[foot]).sum(1)+(vertical@mesh.T).min(1))
    return np.stack(result,axis=1)


def segments(mask):
    labels, count = label(mask)
    for k in range(1,count+1):
        indices = np.flatnonzero(labels==k)
        yield indices[0], indices[-1]+1


def persistent_mask(mask, fps):
    """Rank sustained problems for repair without removing raw audit failures."""
    result = np.zeros_like(mask, dtype=bool)
    for start, end in segments(mask):
        if end - start >= np.ceil(.30 * fps):
            result[start:end] = True
    return result


def jump_protection(flight, fps):
    """Keep the approach, impulse, airborne motion and landing together."""
    mask = np.zeros_like(flight, dtype=bool)
    for lo, hi in segments(flight):
        mask[max(0, lo-int(np.ceil(.4*fps))):hi+int(np.ceil(.3*fps))] = True
    return mask


def protected_dynamics_interior(protected, fps):
    """Samples whose entire derivative and smoothing stencil is protected."""
    from scipy.ndimage import maximum_filter1d
    # Dynamics.evaluate uses two centered derivatives and a 4-sigma Gaussian.
    radius = 2 + int(4*.067*fps + .5)
    return ~maximum_filter1d(~protected, size=2*radius+1, mode="nearest")


def correction_envelope(blocked, fps):
    """Keep the original pose across rejected frames and adjacent interpolation seams."""
    from scipy.ndimage import distance_transform_edt
    if not np.any(blocked):
        return np.ones(len(blocked))
    t = np.clip((distance_transform_edt(~blocked)-1)/max(1, round(fps/6)), 0, 1)
    return t**3 * (10 + t*(-15 + 6*t))


class Repair:
    def __init__(self, motion, robot, desired, friction=.65):
        self.motion = motion
        self.dynamics = Dynamics(robot,friction)
        self.robot = robot
        self.meshes = robot_sole_vertices(robot)
        self.desired = np.asarray(desired)
        if set(motion.names) != {j.name for j in read_joints(robot) if j.axis is not None}:
            raise ValueError("Balance analysis needs a complete matching robot and joint set")
        if len(motion.q)<5:
            raise ValueError("Expected at least five motion samples")
        if self.desired.shape != (len(motion.q),2) or not np.isfinite(self.desired).all():
            raise ValueError("Expected one pair of source sole targets per frame")
        self.stance = self.desired < .01
        self.flight = (self.desired > .025).all(1)
        self.joints = [j for j in read_joints(robot) if j.axis is not None and
                       any(key in j.name for key in ("hip_", "knee_", "ankle_"))]
        if len(self.joints) != 12:
            raise ValueError("Expected two six-axis legs")
        self.cols = [motion.names.index(j.name) for j in self.joints]
        self.waist = [motion.names.index(f"waist_{key}_joint") for key in ("roll","pitch")]
        self.before = self.dynamics.evaluate(motion,self.stance)
        self.initial_loads = self.dynamics.loads(self.before)
        self.heights = soles(motion,robot,self.meshes,True)

    def windows(self):
        fps = self.motion.fps
        gap = np.linalg.norm(self.before.miss,axis=1)
        # Ignore isolated pressure spikes at impacts; preserve all airborne poses.
        active = np.zeros(len(gap),bool)
        sustained = persistent_mask((gap > .015) & self.stance.any(1), fps)
        for lo,hi in segments(sustained):
            active[max(lo-round(.5*fps),0):hi+round(.5*fps)] = True
        windows = []
        for start, end in segments(active & ~jump_protection(self.flight, fps)):
            if end-start < 9 or not np.any(gap[start:end]>.015):
                continue
            for indices in np.array_split(np.arange(start,end),int(np.ceil((end-start)/(fps*5)))):
                if np.any(sustained[indices]):
                    windows.append((int(indices[0]),int(indices[-1])+1))
        return windows

    def trial(self, source, edit):
        delta = source.delta.astype(float).copy()
        delta[:,self.cols] += edit[:,5:17]
        delta[:,self.waist] += edit[:,17:19]
        rotation = Rotation.from_rotvec(np.column_stack((edit[:,3:5],np.zeros(len(edit))))).as_matrix()
        return replace(source,delta=delta,root_pos=source.root_pos+edit[:,:3],root_rot=rotation@source.root_rot)

    def foot_jacobian(self, clip):
        rot,pos = robot_fk(self.robot,clip.names,clip.q,links=FEET)
        n = len(clip.q)
        jac = np.zeros((n,12,23))
        poses = []
        for side,foot in enumerate(FEET):
            ankle = np.einsum("tij,tj->ti",clip.root_rot,pos[foot])
            poses.append((clip.root_pos+ankle,clip.root_rot@rot[foot]))
            rows = jac[:,side*6:side*6+6]
            rows[:,:3,:3] = np.eye(3)
            rows[:,:3,3:5] = -cross_matrix(ankle)[:,:,:2]
            rows[:,3:,3:5] = np.eye(3)[:,:2]
            rows[:,:2,19+2*side:21+2*side] = -np.eye(2)
            for col,joint in enumerate(self.joints):
                if joint.name.split("_")[0] != foot.split("_")[0]:
                    continue
                axis = clip.root_rot @ rot[joint.parent] @ joint.r0 @ joint.axis
                center = pos[joint.parent]+rot[joint.parent]@joint.p0
                arm = ankle-np.einsum("tij,tj->ti",clip.root_rot,center)
                rows[:,:3,5+col] = np.cross(axis,arm)
                rows[:,3:,5+col] = axis
        return block(jac),poses

    def soften_edge(self, poses, stance, fps):
        # A small roll about the low contact point can restore support across
        # the width of the foot. Preserve toe vs heel, yaw and the sole minimum.
        adjusted = []
        for side,(ankle, orientation) in enumerate(poses):
            up = orientation[:,2]
            roll = np.arctan2(up[:,1],up[:,2])
            eligible = stance[:,side] & (np.abs(roll)<np.deg2rad(6))
            envelope = gaussian_filter1d(eligible.astype(float),.07*fps)
            envelope[:2] = envelope[-2:] = 0
            angle = -np.clip(roll,-.07,.07)*envelope*eligible
            correction = Rotation.from_euler("x",angle[:,None]).as_matrix()
            tilted = orientation @ correction
            mesh = self.meshes[side]
            before = up @ mesh.T
            pivot = mesh[before.argmin(1)]
            position = ankle+np.einsum("tij,tj->ti",orientation-tilted,pivot)
            position[:,2] = ankle[:,2]+before.min(1)-(tilted[:,2]@mesh.T).min(1)
            adjusted.append((position,tilted))
        return adjusted

    def fit(self, lo, hi, level):
        source = replace(self.motion,delta=self.motion.delta[lo:hi],
            root_pos=self.motion.root_pos[lo:hi],root_rot=self.motion.root_rot[lo:hi])
        n, fps = hi-lo, source.fps
        stance = self.stance[lo:hi]
        # Absolute edits: pelvis xyz, world tilt, legs, waist tilt, two foot placements.
        scale = np.r_[.03,.03,.01,.05,.05,np.full(12,.10),.035,.035,np.full(4,.02)]
        bounds = scale.copy()
        bounds[5:17] = np.deg2rad(5.)
        bounds[:5] = [.015,.015,.005,.025,.025]
        bounds[17:19] = .025
        if level==1:
            bounds[2:5] = 0
            bounds[17:] = 0
        elif level==2:
            bounds[19:] = 0
        else:
            bounds[:5] = [.03,.03,.008,.035,.035]
            bounds[19:] = .009
        # Inscribed polygon bounds the Euclidean horizontal displacement.
        lower = np.tile(-bounds,(n,1))
        upper = -lower
        cols = self.cols+self.waist
        limits = {j.name:j for j in self.dynamics.motors}
        moving = [limits[source.names[k]] for k in cols]
        lower[:,5:19] = np.maximum(lower[:,5:19],[j.lower for j in moving]-source.q[:,cols]-5e-7)
        upper[:,5:19] = np.minimum(upper[:,5:19],[j.upper for j in moving]-source.q[:,cols]+5e-7)
        lower[:2] = upper[:2] = lower[-2:] = upper[-2:] = 0
        identity = sparse.eye(n*23,format="csr")
        rate = sparse.kron(series(n,1),sparse.eye(23),format="csr")
        rates = np.tile(np.r_[.12,.12,.06,.25,.25,[j.velocity for j in moving],.08,.08,.08,.08],(n-1,1))/fps
        base_rate = np.zeros_like(rates)
        base_rate[:,5:19] = np.diff(source.q[:,cols],axis=0)
        for side in range(2):
            locked = stance[:-1,side]&stance[1:,side]
            rates[locked,19+side*2:21+side*2] = 0
        angles = np.pi*np.arange(8)/4
        disk = np.column_stack([np.cos(angles),np.sin(angles)])
        planes = np.zeros((40,23))
        for k,col in enumerate([0,19,21,3,17]):
            planes[8*k:8*k+8,col:col+2] = disk
        cap = np.tile(np.repeat(bounds[[0,19,21,3,17]],8)*np.cos(np.pi/8),n)
        edit_rates = np.tile(np.r_[np.full(12,.6),.20,.20],n-1)/fps
        joint_rate = sparse.kron(series(n,1),np.eye(23)[5:19])
        inequalities = sparse.vstack([identity,-identity,rate,-rate,sparse.kron(sparse.eye(n),planes),
                                      joint_rate,-joint_rate])
        ceiling = np.r_[upper.ravel(),-lower.ravel(),(rates-base_rate).ravel(),(rates+base_rate).ravel(),
                        cap,edit_rates,edit_rates]
        regularizer = sparse.vstack([sparse.kron(series(n,k),sparse.diags(1/scale))*factor
                          for k,factor in enumerate([1,.07*fps,(.085*fps)**2,(.07*fps)**3])])
        # Linear preview of centroidal displacement incl. acceleration. Recompute
        # full angular momentum and true support geometry after each update.
        smooth = sparse.csr_matrix(gaussian_filter1d(np.eye(n),.067*fps,axis=0))
        diff = sparse.csr_matrix(np.gradient(np.eye(n),axis=0))*fps
        current = source
        edit = np.zeros((n,23))
        _, original = self.foot_jacobian(source)
        if level == 4:
            original = self.soften_edge(original,stance,fps)
        for step in range(4):
            state = self.dynamics.evaluate(current,stance)
            correction = state.miss
            if step == 2:
                _, correction = self.dynamics.loads(state, return_feedback=True)
            jac,poses = self.foot_jacobian(current)
            errors = []
            for side,((p,r),(p0,r0)) in enumerate(zip(poses,original)):
                shift = edit[:,19+side*2:21+side*2]
                errors.extend([p-p0-np.column_stack([shift,np.zeros(n)]),
                               Rotation.from_matrix(r@r0.swapaxes(-1,-2)).as_rotvec()])
            residual = np.column_stack(errors).ravel()
            # Approximate COM Jacobian using each joint's distal mass.
            rotations,positions = robot_fk(self.robot,current.names,current.q)
            body = np.stack([positions[k]+rotations[k]@c for k,c in
                             zip(self.dynamics.links,self.dynamics.offset)],axis=1)
            com_jac = np.zeros((n,2,23))
            com_jac[:,:,:2] = np.eye(2)
            com_jac[:,:,3:5] = -cross_matrix(state.com-current.root_pos)[:,:2,:2]
            for k,j in enumerate(moving):
                mask = self.dynamics.tree[next(i for i,motor in enumerate(self.dynamics.motors) if motor.name==j.name)]
                arm = body[:,mask]-(positions[j.parent]+rotations[j.parent]@j.p0)[:,None]
                weighted = np.einsum("tbi,b->ti",arm,self.dynamics.mass[mask])/self.dynamics.mass.sum()
                axis = rotations[j.parent]@j.r0@j.axis
                com_jac[:,:,5+k] = np.einsum("tij,tj->ti",current.root_rot,np.cross(axis,weighted))[:,:2]
            preview = sparse.eye(n)-sparse.diags(state.com[:,2]/9.81)@smooth@diff@diff
            offset = np.zeros_like(com_jac)
            for side in range(2):
                share = stance[:,side]/np.maximum(stance.sum(1),1)
                offset[:,:,19+2*side:21+2*side] = share[:,None,None]*np.eye(2)
            dynamics = sparse.kron(preview,sparse.eye(2))
            mapping = sparse.hstack([-block(offset),dynamics])
            coupling = sparse.hstack([block(com_jac),-sparse.eye(2*n)])
            previous = np.r_[edit.ravel(), block(com_jac)@edit.ravel()]
            gain = sparse.diags(np.repeat(stance.any(1).astype(float),2))/0.02
            weights = sparse.diags(np.tile([8000.,8000.,30000.,1200.,1200.,1200.],n*2))
            padding = sparse.csr_matrix
            objective = sparse.vstack([
                sparse.hstack([regularizer,padding((regularizer.shape[0],2*n))]),gain@mapping,
                sparse.hstack([weights@jac,padding((jac.shape[0],2*n))])],format="csr")
            target = np.r_[np.zeros(regularizer.shape[0]),gain@(mapping@previous+correction.ravel()),
                           weights@(jac@edit.ravel()-residual)]
            result = solve_qp(objective.T@objective,-objective.T@target,
                         coupling,np.zeros(2*n),sparse.hstack([inequalities,padding((len(ceiling),2*n))]),ceiling)
            edit = result[:n*23].reshape(n,23)
            current = self.trial(source,edit)
        return current

    def check_geometry(self, candidate):
        heights = soles(candidate,self.robot,self.meshes,True)
        n = len(self.stance)
        _, left, right = sample_brackets(n)
        locked = (self.desired[left]==0)&(self.desired[right]==0)
        delta = heights-self.heights
        joint = validate_joint_positions(candidate.q,candidate.names,candidate.fps,self.robot)
        return dict(joint=joint, peak_sole_change_mm=float(np.max(abs(delta))*1000),
                    flight_frames=int(self.flight.sum()),
                    flight_poses_preserved=all(np.array_equal(a[self.flight],b[self.flight]) for a,b in
                        [(candidate.delta,self.motion.delta),(candidate.root_pos,self.motion.root_pos),
                         (candidate.root_rot,self.motion.root_rot)]),
                    lost_flights=int(np.sum(self.flight & (heights[:n].min(1)<=.015))),
                    stance_regression=int(np.sum(locked & ((heights<np.minimum(self.heights,-.0003)-1e-6)
                                              | (heights>np.maximum(self.heights,.003)+1e-6)))))

    def window(self, bounds):
        lo,hi = bounds
        stance = self.stance[lo:hi]
        base = np.linalg.norm(self.before.miss[lo:hi],axis=1)
        best = None
        report = dict(start=lo,end=hi,trials=[],selected=0)
        score = np.mean(base**2)
        original_load = self.initial_loads[lo:hi][stance.any(1)]
        def wrench_error(load):
            return np.mean(load[:,0]**2+load[:,1]**2+np.maximum(load[:,2]-1,0)**2)
        old_error = wrench_error(original_load)
        for level in (1,2,3,4):
            try:
                candidate = self.fit(lo,hi,level)
            except RuntimeError as err:
                report['trials'].append(dict(level=level,error=str(err)))
                continue
            height = soles(candidate,self.robot,self.meshes,True)
            old = soles(replace(candidate,delta=self.motion.delta[lo:hi],root_pos=self.motion.root_pos[lo:hi],
                                root_rot=self.motion.root_rot[lo:hi]),self.robot,self.meshes,True)
            _,left,right = sample_brackets(hi-lo)
            fixed = (self.desired[lo:hi][left]==0)&(self.desired[lo:hi][right]==0)
            if level>1 and fixed.any():
                # Restore sub-mm sole drift using a smooth bounded root-height edit.
                weights = sparse.vstack([sparse.eye(hi-lo),series(hi-lo,2)*3])
                coordinates,low,high = sample_brackets(hi-lo)
                mix = coordinates-low
                rows = np.arange(len(mix))
                interp = sparse.coo_matrix((np.r_[1-mix,mix],(np.r_[rows,rows],np.r_[low,high])),
                                           shape=(len(mix),hi-lo)).tocsr()
                selected = interp[np.where(fixed)[0]]
                current_z = candidate.root_pos[:,2]-self.motion.root_pos[lo:hi,2]
                limit = .005 if level==2 else .008
                upper = np.minimum(.001,limit-current_z)
                lower = np.minimum(.001,limit+current_z)
                lower[:2] = lower[-2:] = upper[:2] = upper[-2:] = 0
                bounds = np.r_[np.maximum(.00298,old[fixed])-height[fixed],
                               height[fixed]-np.minimum(-.00028,old[fixed]),upper,lower]
                if bounds.min()<0:
                    try:
                        dz = solve_qp(weights.T@weights,np.zeros(hi-lo),sparse.csr_matrix((0,hi-lo)),
                            np.empty(0),sparse.vstack([selected,-selected,sparse.eye(hi-lo),-sparse.eye(hi-lo)]),bounds)
                        candidate.root_pos[:,2] += dz
                        height += (interp@dz)[:,None]
                    except RuntimeError as err:
                        report["trials"].append(dict(level=level,error=str(err),geometry_ok=False))
                        continue
            geometry_ok = (np.max(np.abs(height-old)) < .005 and
                           np.all(height[fixed]>=np.minimum(old[fixed],-.0003)-1e-6) and
                           np.all(height[fixed]<=np.maximum(old[fixed],.003)+1e-6))
            new = self.dynamics.evaluate(candidate,stance)
            gap = np.linalg.norm(new.miss,axis=1)
            loss = np.mean(gap**2)
            report['trials'].append(dict(level=level,geometry_ok=bool(geometry_ok),
                                        before_rms_m=float(np.sqrt(np.mean(base**2))),
                                        after_rms_m=float(np.sqrt(loss))))
            if geometry_ok and loss < score*.98:
                load = self.dynamics.loads(new)[stance.any(1)]
                error = wrench_error(load)
                report["trials"][-1].update(before_load_error=float(old_error),after_load_error=float(error))
                if error > old_error + 1.e-6:
                    continue
                best,score = candidate,loss
                report["selected"] = level
                if gap.max()<=.015:
                    break
        return report,best

    def repair(self, directory, workers=1, interval=None):
        from concurrent.futures import ThreadPoolExecutor
        delta = self.motion.delta.copy()
        root = self.motion.root_pos.copy()
        rot = self.motion.root_rot.copy()
        windows = self.windows()
        if interval is not None:
            windows = [(a,b) for a,b in windows if b>interval[0] and a<interval[1]]
        reports = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for report,best in pool.map(self.window,windows):
                reports.append(report)
                if best is not None:
                    span = slice(report["start"],report["end"])
                    delta[span],root[span],rot[span] = best.delta,best.root_pos,best.root_rot
        return self.encode(directory/"trial.h5",delta,root,rot),reports

    def encode(self, path, delta, root, rot):
        write_motion(self.motion,path,delta,root_pos=root,root_rot=rot,attributes=dict(
            staging_only=True,collision_optimization_applied=False,without_collision_validated=False,
            arm_motion_validated=False,body_collision_validated=False,balance_protocol="centroidal-support-v2",
            training_h5_ready=False,balance_passed=False))
        # Preserve encoded channels outside edited intervals, including flight and seams.
        import h5py
        with h5py.File(self.motion.path) as original, h5py.File(path,"r+") as target:
            for key,changed in (("root_pos_delta",np.any(root!=self.motion.root_pos,axis=1)),
                                ("root_quat_delta_wxyz",np.any(rot!=self.motion.root_rot,axis=(1,2)))):
                data = target[key][:]
                data[~changed] = original[key][:len(data)][~changed]
                if key == "root_quat_delta_wxyz":
                    for k in range(1,len(data)):
                        if data[k-1]@data[k]<0:
                            data[k] *= -1
                target[key][:] = data
        return read_motion(path)

    def body_conflicts(self, candidate, body_usd, device):
        """Check the G1 body proxy and original sole schedule, not head or mesh collisions."""
        from .smoothing import GroundProblem
        names = {j.name for j in read_joints(body_usd) if j.axis is not None}
        cols = [i for i, name in enumerate(candidate.names) if name in names]
        extra = set(candidate.names) - names
        if len(cols) != len(names) or any(not n.startswith("neck_") for n in extra):
            raise ValueError("Body proxy must match all joints except optional neck axes")
        body = replace(candidate, names=[candidate.names[i] for i in cols],
                       delta=candidate.delta[:,cols], baseline=candidate.baseline[cols])
        problem = GroundProblem(body, body_usd, device=device, desired=self.desired,
                                sole_vertices=robot_sole_vertices(body_usd))
        n = len(body.q)
        heights = problem.reference_heights[:n]
        stance = (heights < .015).any(1) | self.stance.any(1)
        rows = np.flatnonzero(stance)
        feet = heights[rows].argmin(1)
        problem.height_upper[rows,feet] = np.minimum(problem.height_upper[rows,feet], .0248)
        audit = problem.audit(body.q, root_channels_unchanged=True, desired=self.desired,
                              require_arm_improvement=False)
        h = soles(candidate,self.robot,self.meshes,True)
        _, left, right = sample_brackets(n)
        locked = (self.desired[left]==0) & (self.desired[right]==0)
        bad = np.flatnonzero((locked & ((h < np.minimum(self.heights,-.0003)-1e-6) |
                                       (h > np.maximum(self.heights,.003)+1e-6))).any(1))
        floating = np.flatnonzero((h[:n]>.025).all(1) & self.stance.any(1))
        conflicts = np.unique(np.r_[audit['proxy_bad_frames'], audit['foot_height_bound_bad_frames'],
                                    left[bad],right[bad],floating]).astype(int)
        if not len(conflicts) and not audit["passed"]:
            raise RuntimeError("Body constraints failed outside recoverable collision/height samples")
        return conflicts

    def protect_geometry(self, candidate, directory, rejected_frames, attempts=10):
        """Fade edits out near geometry violations. Recheck the encoded result after every pass.

        rejected_frames must check the entire motion, including both endpoints of bad
        subframe samples. The caller still runs the full dynamics and final mesh audits.
        """
        source = self.motion
        blocked = np.zeros(len(source.q), dtype=bool)
        rv = Rotation.from_matrix(candidate.root_rot @ source.root_rot.transpose(0,2,1)).as_rotvec()
        current = candidate
        for attempt in range(attempts+1):
            bad = np.asarray(rejected_frames(current))
            if not bad.size:
                return current
            if (bad.ndim != 1 or bad.dtype.kind not in 'iu' or
                    np.any(bad < 0) or np.any(bad >= len(blocked))):
                raise ValueError("Invalid rejected frame indices")
            if attempt == attempts or blocked[bad].all():
                raise RuntimeError("Geometry checks failed after restoring original poses")
            blocked[bad] = True
            weight = correction_envelope(blocked, source.fps)[:,None]
            def blend(a, b):
                return np.where(weight == 1, b, a + (b-a)*weight)
            rot = Rotation.from_rotvec(rv*weight).as_matrix() @ source.root_rot
            rot[weight[:,0]==0] = source.root_rot[weight[:,0]==0]
            rot[weight[:,0]==1] = candidate.root_rot[weight[:,0]==1]
            current = self.encode(directory/f"geometry_{attempt}.h5",
                blend(source.delta,candidate.delta), blend(source.root_pos,candidate.root_pos), rot)

    def guard_windows(self, candidate, windows, directory):
        """Re-evaluate with the full time context and roll back offending windows."""
        original = self.motion
        previous = self.failures(self.before,self.initial_loads)
        delta = candidate.delta.copy()
        root = candidate.root_pos.copy()
        rotation = candidate.root_rot.copy()
        margin = round(4*.067*original.fps)+3
        while True:
            state = self.dynamics.evaluate(candidate,self.stance)
            added = self.failures(state,self.dynamics.loads(state)) & ~previous
            if not added.any():
                final = directory/"balance_candidate.h5"
                import shutil
                with candidate.path.open("rb") as src, final.open("xb") as dst:
                    shutil.copyfileobj(src,dst)
                return read_motion(final)
            changed = False
            for window in windows:
                lo,hi = window["start"],window["end"]
                nearby = np.flatnonzero(added[max(0,lo-margin):hi+margin])
                if window["selected"] and len(nearby):
                    window["rollback_frames"] = (nearby+max(0,lo-margin)).tolist()
                    window["selected"] = 0
                    delta[lo:hi] = original.delta[lo:hi]
                    root[lo:hi] = original.root_pos[lo:hi]
                    rotation[lo:hi] = original.root_rot[lo:hi]
                    changed = True
            if not changed:
                raise RuntimeError("New failures outside correction windows")
            number = sum(bool(w.get("rollback_frames")) for w in windows)
            candidate = self.encode(directory/f"guarded_{number}.h5",delta,root,rotation)

    def failures(self, state, loads):
        gap = np.linalg.norm(state.miss,axis=1)
        known = self.stance.any(1) | self.flight
        return ((gap>.015)|(loads[:,0]>.05)|(loads[:,1]>.015)|(loads[:,2]>1.001)) & known

    def audit(self, motion, directory, label):
        state = self.before if motion is self.motion else self.dynamics.evaluate(motion,self.stance)
        loads = self.initial_loads if state is self.before else self.dynamics.loads(state)
        support = self.stance.any(1)
        unknown = ~support & ~self.flight
        gap = np.linalg.norm(state.miss,axis=1)
        failed = self.failures(state,loads)
        sustained = persistent_mask(failed, motion.fps)
        np.savez_compressed(directory/f"{label}.npz",support=self.stance,flight=self.flight,
            unknown=unknown,com=state.com,cop=state.cop,miss_m=gap,force_error_bw=loads[:,0],sustained=sustained,
            moment_error_bw_m=loads[:,1],motor_ratio=loads[:,2],failed=failed,active=state.active)
        geometry = self.check_geometry(motion)
        protected = jump_protection(self.flight, motion.fps)
        fixed = protected_dynamics_interior(protected, motion.fps)
        # Include the last grounded and first landing samples in the momentum comparison.
        edges = np.flatnonzero(np.diff(self.flight))
        boundary = np.unique(np.r_[edges,edges+1])
        def peak(delta):
            return float(np.linalg.norm(delta,axis=-1).max(initial=0.))
        geometry.update(
            protected_frames=int(protected.sum()),
            jump_sequence_preserved=all(np.array_equal(a[protected], b[protected]) for a,b in
                ((motion.delta,self.motion.delta),(motion.root_pos,self.motion.root_pos),
                 (motion.root_rot,self.motion.root_rot))),
            boundary_linear_momentum_change_kg_m_s=peak(
                (state.linear_momentum-self.before.linear_momentum)[boundary]),
            boundary_angular_momentum_change_kg_m2_s=peak(
                (state.angular_momentum-self.before.angular_momentum)[boundary]),
            max_foot_xy_edit_m=peak(state.points[:,:,:2]-self.before.points[:,:,:2]),
            max_root_xy_edit_m=peak((motion.root_pos-self.motion.root_pos)[:,:2]),
            max_joint_edit_deg=float(np.rad2deg(np.max(np.abs(motion.q-self.motion.q)))))
        ok = (geometry['joint']['passed'] and geometry['lost_flights']==0 and
              geometry['jump_sequence_preserved'] and
              geometry['boundary_linear_momentum_change_kg_m_s']<1e-6 and
              geometry['boundary_angular_momentum_change_kg_m2_s']<1e-6 and
              geometry['max_root_xy_edit_m']<=.030001 and
              geometry['max_foot_xy_edit_m']<=.010001 and
              geometry['max_joint_edit_deg']<=5.0001 and
              geometry['stance_regression']==0 and geometry['flight_poses_preserved'] and
              geometry['peak_sole_change_mm']<=5.01)
        return dict(path=str(motion.path),sha256=sha256(motion.path),frames=len(gap),known_support=int(support.sum()),
            unknown=int(unknown.sum()),flight=int(self.flight.sum()),failed_frames=int(failed.sum()),
            failed_support_frames=int((failed & support).sum()),
            failed_flight_frames=int((failed & self.flight).sum()),
            failed_inside_protected_stencil=int((failed & fixed).sum()),
            support_rms_m=float(np.sqrt(np.mean(gap[support]**2))) if support.any() else None,
            support_p95_m=float(np.percentile(gap[support],95)) if support.any() else None,
            sustained_frames=int(sustained.sum()),
            sustained_ranges=[[int(a),int(b)] for a,b in segments(sustained)],
            failed_ranges=[[int(a),int(b)] for a,b in segments(failed)],
            geometry=geometry,geometry_passed=ok,passed=bool(ok and not np.any(failed|unknown)))


def run_balance(motion, robot, desired, directory, *, repair=True, workers=1, friction=.65, interval=None,
                body_proxy=None, device="cpu"):
    import json
    if interval is not None and not (0<=interval[0]<interval[1]<=len(motion.q)):
        raise ValueError("Interval outside motion")
    if workers < 1 or not np.isfinite(friction) or friction<=0:
        raise ValueError("Invalid worker count or friction")
    directory.mkdir(parents=True,exist_ok=False)
    optimizer = Repair(motion,robot,desired,friction)
    report = dict(robot=str(robot),robot_sha256=sha256(robot),input=str(motion.path),
                  friction=friction,fps=motion.fps,interval=interval,
                  before=optimizer.audit(motion,directory,"before"))
    result = motion
    if repair:
        result,report["windows"] = optimizer.repair(directory,workers,interval)
        if body_proxy is not None:
            initial = directory/"before_geometry"
            initial.mkdir()
            result = optimizer.guard_windows(result,report["windows"],initial)
            report["body_proxy"] = dict(path=str(body_proxy), sha256=sha256(body_proxy), checks=[])
            def check_body(candidate):
                bad = optimizer.body_conflicts(candidate,body_proxy,device)
                report["body_proxy"]["checks"].append(bad.tolist())
                return bad
            result = optimizer.protect_geometry(result,directory,check_body)
        from .single_support import refine
        first = directory/"centroidal"
        first.mkdir()
        result = optimizer.guard_windows(result,report["windows"],first)
        if body_proxy is not None and check_body(result).size:
            raise RuntimeError("Body proxy conflicts after dynamics rollback")
        trial, windows = refine(optimizer, result, directory, interval,
                                check_body if body_proxy is not None else None)
        report["single_support"] = dict(method="offline_inverse_dynamics", windows=windows,
                                        measured_contact=False, baseline=str(result.path))
        import shutil
        final = directory/"balance_candidate.h5"
        with trial.path.open("rb") as src, final.open("xb") as dst:
            shutil.copyfileobj(src,dst)
        result = read_motion(final)
        report["after"] = optimizer.audit(result,directory,"after")
    (directory/"balance.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return optimizer,result,report

