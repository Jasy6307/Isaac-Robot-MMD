"""Independently check the four fixed U3 dance references, without a policy or Kit.

    python -B dancefix_audit.py [U43danceFix]

Reads <run>/inputs and writes <run>/reference_check.json. Exit 1 if an input
or a quality gate fails. Existing reports are checked rather than overwritten.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
from pxr import UsdGeom, UsdSkel

from dance43_reference import SourceSkeleton, landmarks, refs, repo, root
from src.motion_library import ASSET, RIG, digest, geometry, validate
from src.spec import convert
from src.u4_check import audit, collisions, dynamics
from src.u4_ik import fk, rig, limits, links, norm, speeds, tensor

HERE = Path(__file__).resolve().parent
IDS = ('D01', 'D02', 'D03', 'D04')
NONLEG = np.r_[0:5, 11:18, 24:31]
HZ = 30
N = 121


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def shoe_heights(row):
    """Re-read source shoe heights, using exactly the original skinning mask."""
    sk = SourceSkeleton(Path(row['source']))
    mesh = UsdGeom.Mesh.Get(sk.stage, '/Character/Body')
    binding = UsdSkel.BindingAPI(mesh)
    vertices = np.asarray(mesh.GetPointsAttr().Get())
    ids = np.asarray(binding.GetJointIndicesPrimvar().Get()).reshape(-1, 4)
    weights = np.asarray(binding.GetJointWeightsPrimvar().Get()).reshape(-1, 4)
    selection = []
    for side, sign in [('左', 1), ('右', -1)]:
        leg = [i for name, i in sk.names.items()
               if name.startswith(side) and ('足' in name or 'ひざ' in name)]
        belongs = (np.isin(ids, leg) * weights).sum(1) >= .99
        low = vertices[:, 2] < sk.rest[sk.names[side+'足首'], 2, 3] + .005
        selected = np.flatnonzero(belongs & low & (vertices[:, 0] * sign > 0))
        require(len(selected) == 200, f'unexpected number of shoe vertices on {side}')
        selection.append(selected)
    idx = np.concatenate(selection)
    points = np.c_[vertices[idx], np.ones(len(idx))]
    z0 = vertices[idx, 2].min()
    heights = []
    for frame in range(row['start'], row['end'] + 1):
        transforms = np.asarray(sk.query.ComputeSkinningTransforms(frame))
        projected = np.einsum('vi,vwi->vw', points, transforms[ids[idx], :, 2])
        z = (projected * weights[idx]).sum(1)
        heights.append((z-z0).reshape(2, -1).min(1))
    return np.maximum(np.asarray(heights) - .003, 0.)


def pose(x):
    p, o, _, _ = fk(*(tensor(a) for a in (x[:, :3], x[:, 3:12].reshape(-1, 3, 3),
                                          x[:, 12:15], x[:, 15:18], x[:, 18:49], x[:, 49:])))
    return p.numpy(), o.numpy()


def fc_summary(depth, pairs, count, times):
    return dict(samples=len(times), pair_count=count, pairs=pairs, max_depth_mm=float(depth.max()),
                positive_depth_samples=int((depth > 0.).sum()),
                over_1mm=int((depth > 1.).sum()), over_1mm_at=times[depth > 1.].tolist(),
                depth_by_sample_mm=depth.tolist())


def subframes(x):
    """Evaluate 3 interior poses per interval. Do not interpolate link transforms."""
    ticks = np.arange(1, 4*(N-1))
    t = ticks[ticks % 4 != 0] / 4.
    j = np.floor(t).astype(int)
    a = (t-j)[:, None]
    mid = x[j] * (1.-a) + x[j+1] * a
    rr = Rotation.from_matrix(x[:, 3:12].reshape(-1, 3, 3))
    mid[:, 3:12] = Slerp(np.arange(N), rr)(t).as_matrix().reshape(-1, 9)
    depth, pairs, count = collisions(*pose(mid))
    result = fc_summary(depth, pairs, count, t)
    sole = geometry(mid)[2]
    result['minimum_corner_m'] = float(sole[..., 2].min())
    result['ground_penetration_over_1mm_at'] = t[sole[..., 2].min((1, 2)) < -.001].tolist()
    return result


def audit_target(x, heights, source_p):
    p, o = pose(x)
    wr = p[:N, links('wrist_deviation')] - p[:N, :1]
    diff = wr - (source_p[:, 1:3] - source_p[:, :1])
    qa = dict(wrist_rms_cm=float(np.sqrt(np.mean(norm(diff)**2)) * 100.),
              root_shift_cm=float(norm(x[:N, :3] - source_p[:, 0]).max() * 100.))
    arrays = dict(x=x, heights=heights)
    audit(arrays, qa)
    return qa, arrays, wr, p, o


def clocks(x):
    """Check both commanded velocities and finite differences against the rig."""
    y = x[:N].astype(np.float64)
    q = y[:, 18:49]
    r = y[:, 3:12].reshape(-1, 3, 3)
    w = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() * HZ
    v = np.gradient(y[:, :3], axis=0)[:-1] * HZ
    qd = np.gradient(q, axis=0)[:-1] * HZ
    ratios = np.abs(np.diff(q, axis=0) * HZ) / speeds
    violations = np.maximum(limits[:, 0] - q, q - limits[:, 1]).clip(min=0.)
    return dict(
        hold_state_max_diff=float(abs(x[N:] - x[N-1]).max()),
        hold_velocity_peak=float(abs(x[N-1:, np.r_[12:18, 49:80]]).max()),
        root_gradient_error_mps=float(abs(y[:-1, 12:15] - v).max()),
        omega_forward_diff_error_radps=float(abs(y[:-1, 15:18] - w).max()),
        qd_gradient_error_radps=float(abs(y[:-1, 49:] - qd).max()),
        max_q_violation_rad=float(violations.max()),
        q_violation_rad_per_axis=violations.max(0).tolist(),
        max_speed_ratio=float((abs(x[:, 49:])/speeds).max()),
        max_step_speed_ratio=float(ratios.max()),
        step_speed_ratio_per_axis=ratios.max(0).tolist(),
        stored_speed_ratio_per_axis=(abs(x[:, 49:])/speeds).max(0).tolist(),
        max_rotation_error=float(abs(r @ r.transpose(0, 2, 1) - np.eye(3)).max()),
        min_rotation_determinant=float(np.linalg.det(r).min()),
    )


def flight_and_hold(P,R,sole,air):
    """No ground reaction during flight. Retain the original LP score separately."""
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
    effort=np.asarray([j['effort'] for j in rig['joints']])
    idx=np.flatnonzero(air[1:-1])
    f=force[idx,0]
    m=torque[idx,0]
    ratio=np.max(np.abs(free[idx])/effort,axis=1)
    ok=(np.abs(f)<=8).all(axis=1)&(np.abs(m)<=3).all(axis=1)&(ratio<=1.)
    def tail(x):
        return np.concatenate([x[-2:],np.repeat(x[-1:],2,axis=0)])
    held=dynamics(*map(tail,(P,R,sole)))
    return dict(flight_frames=(idx+1).tolist(),force_N=f.tolist(),moment_Nm=m.tolist(),
                flight_effort_fraction=ratio.tolist(),flight_ok=ok.tolist(),hold_transition=bool(held[0]),
                hold_static=bool(held[1]))


def check_one(folder, key, row, old, frozen_hash):
    old_path = refs / (key + '.npz')
    new_path = folder / (key + '.npz')
    require(digest(old_path) == frozen_hash == old['hash'] == row['original_hash'], 'original hash')
    require(digest(new_path) == row['hash'], 'new reference hash')
    for col in ('name', 'source', 'sha', 'start', 'end'):
        require(row[col] == old[col], f'changed original {col}')
    with np.load(old_path) as data:
        old_x, heights = data['x'], data['source_heights']
    with np.load(new_path) as data:
        x, new_h = data['x'], data['source_heights']
        names, poses = data['names'].tolist(), data['poses']
    require(x.shape == old_x.shape == (181, 80) and np.isfinite(x).all(), 'x shape or nonfinite')
    require(new_h.shape == heights.shape == (N, 2) and np.isfinite(new_h).all(), 'heights shape or nonfinite')
    require(len(names) == len(fk.names) == 35 and set(names) == set(fk.names), 'link names')
    require(poses.shape == (181, 35, 7) and np.isfinite(poses).all(), 'link pose shape or nonfinite')
    require(digest(Path(old['source'])) == old['sha'], 'source USDC hash')
    source, source_r = landmarks(old)
    extracted = shoe_heights(old)
    shoe_err = float(abs(extracted-heights).max())
    require(shoe_err <= 1.e-6, 'original shoe heights disagree with the baked source')

    # Never substitute inherited scalar QA fields in the new manifest for remeasurement.
    prev, base, old_wr, _, _ = audit_target(old_x, heights, source)
    qa, arr, wr, p, o = audit_target(x, heights, source)
    inter = subframes(x[:N].astype(np.float64))
    intra = fc_summary(arr['collision_mm'], qa['pairs'], qa['pair_count'], np.arange(N))
    prev_inter = subframes(old_x[:N].astype(np.float64))
    timing = clocks(x)
    try:
        validate(x)
        library_error = None
    except (ValueError, AssertionError) as exc:
        library_error = str(exc) or type(exc).__name__
    stored = poses[:, [names.index(k) for k in fk.names]]
    xyz = convert(tensor(stored[..., :3])).numpy()
    world = Rotation.from_quat(stored[..., 3:].reshape(-1, 4)).as_matrix().reshape(o.shape)
    rot = convert(tensor(world), 'rotation').numpy()
    fk_check = dict(xyz_max_m=float(norm(p-xyz).max()), matrix_max=float(abs(o-rot).max()),
                    quat_norm_max=float(abs(norm(stored[..., 3:])-1.).max()))
    delta = x[:N, :3].astype(float) - old_x[:N, :3]
    src_delta = x[:N, :3].astype(float) - source[:, 0]
    changes = dict(
        root_max_cm=float(norm(delta).max()*100), root_xy_max_cm=float(norm(delta[:, :2]).max()*100),
        root_z_max_cm=float(abs(delta[:, 2]).max()*100),
        source_root_xy_max_cm=float(norm(src_delta[:, :2]).max()*100),
        source_root_z_max_cm=float(abs(src_delta[:, 2]).max()*100),
        root_orientation_max=float(abs(x[:, 3:12]-old_x[:, 3:12]).max()),
        source_orientation_max=float(abs(x[:N, 3:12].reshape(-1, 3, 3)-source_r).max()),
        nonleg_q_max_rad=float(abs(x[:, 18+NONLEG]-old_x[:, 18+NONLEG]).max()),
        wrist_root_relative_max_cm=float(norm(wr-old_wr).max()*100),
        wrist_world_rms_cm=float(np.sqrt(np.mean(norm(p[:N, links('wrist_deviation')]-source[:, 1:3])**2))*100),
        old_wrist_rms_cm=prev['wrist_rms_cm'], fixed_wrist_rms_cm=qa['wrist_rms_cm'])
    low = arr['sole'][..., 2].min(-1)
    source_air = heights.min(1) > .01
    fixed_air = low.min(1) > .01
    both = lambda mask: np.flatnonzero(mask).tolist()
    near = arr['sole'][..., 2] < .01
    corner_v = norm(np.diff(arr['sole'][..., :2], axis=0)) * HZ
    active = near[1:] & near[:-1]
    contact = dict(
        source_heights_equal=bool(np.array_equal(heights, new_h)), source_recheck_max_m=shoe_err,
        min_corner_m=float(low.min()), target_per_side_rms_cm=(np.sqrt(np.mean((low-heights)**2, axis=0))*100).tolist(),
        source_flight=both(source_air), original_flight=both(base['sole'][..., 2].min((1, 2))>.01),
        fixed_flight=both(fixed_air), lost_flight=both(source_air & ~fixed_air),
        extra_flight=both(~source_air & fixed_air), near_corner_intervals=int(active.sum()),
        slip_p95_mps=float(np.quantile(corner_v[active], .95)), slip_peak_mps=float(corner_v[active].max()),
        loaded_source_proxy_lifted_target_foot_frames=int(((heights <= .002) & (low > .01)).sum()))
    loads=flight_and_hold(p[:N],o[:N],arr['sole'],fixed_air)
    on_ground=arr['id_ok'][~fixed_air[1:-1]]
    loads.update(supported_count=int(on_ground.size),supported_ok=int(on_ground.sum()))
    checks = dict(
        supported_dynamics=bool(on_ground.all()), flight_dynamics=all(loads['flight_ok']),
        hold_dynamics=loads['hold_transition'] and loads['hold_static'],
        interframe_ground=inter['minimum_corner_m']>=-.001,
        source_heights=contact['source_heights_equal'],
        flight_frames=np.array_equal(fixed_air, source_air),
        minimum_ground_height=contact['min_corner_m'] >= -1.e-5,
        unchanged_root_rotation=changes['root_orientation_max'] <= 1.e-6 and changes['source_orientation_max'] <= 1.e-6,
        unchanged_upper_body=changes['nonleg_q_max_rad'] <= 1.e-6,
        reference_valid=library_error is None,
        held=timing['hold_state_max_diff'] <= 1.e-6 and timing['hold_velocity_peak'] <= 1.e-6,
        speeds=max(timing['max_step_speed_ratio'],timing['max_speed_ratio']) <= 1.00001,
        limits=timing['max_q_violation_rad'] <= 1.e-6,
        time_alignment=max(timing['root_gradient_error_mps'],timing['omega_forward_diff_error_radps'],
                           timing['qd_gradient_error_radps']) <= 1.e-5,
        cached_fk=max(fk_check.values()) <= 1.e-5,
        fcl_samples=intra['samples']==121 and inter['samples']==360 and intra['pair_count']==inter['pair_count']==87,
        fcl_frames=intra['over_1mm']==0,
        fcl_intervals=inter['over_1mm']==0,
        u4_qa=not qa['warnings'] and qa['id_frames']==119)
    fails = [name for name, ok in checks.items() if not ok]
    return dict(name=row['name'], source_frames=[row['start'],row['end']], original_hash=old['hash'],
                reference_sha256=row['hash'], passed=not fails, failures=fails, checks=checks,
                qa=qa, loads=loads, original_qa=prev, timing=timing, validation_error=library_error, fk=fk_check,
                changes=changes, contact=contact, feasible_count=int(arr['id_ok'].sum()),
                infeasible_frames=(np.flatnonzero(~arr['id_ok'])+1).tolist(),
                frame_fcl=intra, interframe_fcl=inter, original_interframe_fcl=prev_inter)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', default='U43danceFix')
    name = parser.parse_args().run
    if not name.isidentifier() or name == refs.name:
        parser.error('Expected a single run name')
    folder = root/name/'inputs'
    destination = root/name/'reference_check.json'
    old_file = refs/'manifest.json'
    current = folder/'manifest.json'
    prior_file = root/'U3dance_eval/result.json'
    old, rows, prior = read(old_file), read(current), read(prior_file)['metrics']
    require(set(rows) == set(old) == set(prior) == set(IDS), 'Expected exactly the four original dance labels')
    files = [old_file, current, prior_file, RIG, ASSET, Path(__file__), HERE/'dance43_reference.py',
             HERE/'src/u4_check.py', HERE/'src/u4_ik.py', HERE/'src/kinematics.py', HERE/'src/motion_library.py']
    hashes = {f.relative_to(repo).as_posix(): digest(f) for f in files}
    report = dict(run=name, inputs=hashes, hz=HZ, hold_steps=60, method=[
        'Offline only. Source hash, original NPZ hash, source frames, height array and original yaw normalization are fixed.',
        'Restart frame 0 plus 120 movement intervals, 60 exact hold steps. Root/q velocities use gradients, '
        'omega uses world forward differences. Derivative tolerance 1e-5. Angular speed limit ratio <=1.00001.',
        'The 31 angle limits have 1e-6 rad tolerance. Nonleg poses and root rotation are fixed to 1e-6. '
        'All stored link transforms must match FK to 1e-5. Root displacement gate is versus the original source.',
        'Original skinning mask rechecked from each USDC (200 vertices per shoe, 3 mm allowance). '
        'Both feet above 1 cm must match frame by frame. Target minimum corner >= -1e-5 m at integer frames.',
        'U4 thresholds: <=1 mm penetration, <=10 cm/s near-corner slip, <=2 cm shoe RMS, >=80% '
        'feasible inner frames, <=8 cm wrist RMS relative to pelvis and <=10 cm peak source root error.',
        'Dynamics on frames 1..119 uses 8 N and 3 Nm tolerances, omits internal contacts and counts '
        'frames with no sole corner within 1 cm as infeasible. This is a screen, not a guarantee.',
        'Additional checks use the same component tolerances for floating-base load with zero reaction '
        'during flight and verify all free joint torques, the transition to hold and static hold separately.',
        '87 unfiltered primitive pairs at 121 target samples and independently at 360 interior samples '
        '(.25, .50, .75). Root Slerp, linear root position and joint angles, then FK. Same 1 mm gate; '
        'positive overlaps and interpolated ground excursions are also listed. No continuous or mesh guarantee.',
        'Root shift in qa is versus the source. changes.root_max_cm compares fixed versus original NPZ. '
        'Wrist RMS uses pelvis-relative hand positions in world axes; global wrist RMS is diagnostic only. '
        'All old scalar quality fields in the new manifest are ignored.'],
        clips={})
    for key in IDS:
        try:
            with torch.no_grad():
                item = check_one(folder, key, rows[key], old[key], prior[key]['ref_hash'])
        except (ValueError, AssertionError, OSError, KeyError, RuntimeError) as exc:
            item = dict(passed=False, failures=['input_or_audit'], error=f'{type(exc).__name__}: {exc}')
        report['clips'][key] = item
        print(key, item['passed'], item['failures'], item.get('error',''), item.get('qa',{}).get('warnings',[]), flush=True)
    require(all(digest(repo/k)==v for k,v in hashes.items()), 'Inputs changed during audit')
    for k, result in report['clips'].items():
        if 'reference_sha256' in result:
            require(digest(folder/(k+'.npz'))==result['reference_sha256'], 'Input changed during audit')
    report['passed'] = all(v['passed'] for v in report['clips'].values())
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if destination.exists():
        require(read(destination) == report, 'Previous report exists and differs; choose a new run folder')
    else:
        with destination.open('x', encoding='utf8') as f:
            f.write(payload+'\n')
    require(read(destination) == report, 'Verification failed')
    print(destination)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
