"""Offline audit of the unmodified U3 dance windows. No policy, simulator, or fitting."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from src.motion_library import ASSET, RIG, digest, validate
from src.spec import convert
from src.u4_check import audit
from src.u4_ik import fk, links, norm, tensor

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))
from source.train_workflow.utils.retarget.upper_body_ik import SourceSkeleton

root = repo / 'output/mimicnow_h1'
refs = root / 'U3dance_v2'
destination = root / 'U43dance/reference_check.json'


def landmarks(row):
    """Check pelvis and wrists independently against the hashed baked source."""
    src = Path(row['source'])
    assert digest(src) == row['sha']
    sk = SourceSkeleton(src)
    assert sk.first == 0 and sk.fps == 30 and row['end'] - row['start'] == 120
    ids = [sk.names[k] for k in ('下半身', '左手首', '右手首', '左足首', '右足首')]
    raw = np.stack([sk.frame(i/30)[ids] for i in range(row['start'], row['end'] + 1)])
    c = sk.to_robot
    rot = c @ raw[:, 0, :3, :3] @ sk.rest[ids[0], :3, :3].T @ c.T
    yaw = np.arctan2(rot[0, 1, 0], rot[0, 0, 0])
    turn = Rotation.from_rotvec([0., 0., -yaw]).as_matrix()
    p = raw[..., :3, 3] @ c.T
    return (p - p[0, 0] * [1, 1, 0]) @ turn.T, turn @ rot


def audit_clip(key, row, prior):
    path = refs / (key + '.npz')
    assert digest(path) == row['hash'] == prior['ref_hash']
    with np.load(path) as data:
        x, heights = data['x'], data['source_heights']
        poses = data['poses'][:, [data['names'].tolist().index(k) for k in fk.names]]
    assert x.shape == (181, 80) and heights.shape == (121, 2)
    assert np.all(x[120:] == x[120]) and np.isfinite(heights).all()
    _, basic = validate(x)
    y = x[:121].astype(np.float64)
    r = y[:, 3:12].reshape(-1, 3, 3)
    p, o, _, _ = fk(*(tensor(a) for a in (y[:, :3], r, y[:, 12:15], y[:, 15:18],
                                            y[:, 18:49], y[:, 49:])))
    positions = p.numpy()
    stored = poses[:121]
    cache_p = convert(tensor(stored[..., :3])).numpy()
    world = Rotation.from_quat(stored[..., 3:].reshape(-1, 4)).as_matrix().reshape(o.shape)
    cache_r = convert(tensor(world), 'rotation').numpy()
    source_p, source_r = landmarks(row)
    dp = y[:, :3] - source_p[:, 0]
    arm = positions[:, links('wrist_deviation')] - positions[:, :1]
    err = arm - (source_p[:, 1:3] - source_p[:, :1])
    qa = dict(root_shift_cm=float(norm(dp).max() * 100),
              wrist_rms_cm=float(np.sqrt(np.mean(norm(err)**2)) * 100))
    arr = dict(x=x, heights=heights)
    audit(arr, qa)
    assert qa['pair_count'] == 87 and qa['id_frames'] == 119
    assert abs(qa['sole_rms_cm'] - row['sole_rms_cm']) < 1e-5
    assert abs(qa['wrist_rms_cm'] - row['wrist_rms_cm']) < 1e-5
    # Dance3 started from the source root XY and only changed Z for shoe height.
    assert source_p[:, 0, 2].min() > .60
    assert abs(qa['root_shift_cm'] - row['max_z_shift_cm']) < 2e-5
    sole = arr['sole']
    low = sole[..., 2].min(axis=-1)
    touching = sole[..., 2] < .01
    mask = touching[1:] & touching[:-1]
    speeds = norm(np.diff(sole[..., :2], axis=0)) * 30
    sliding = mask & (speeds > .10)
    source_low = heights.min(axis=1)
    foot_xy = positions[:, links('ankle_roll'), :2] - source_p[:, 3:5, :2]
    omega = Rotation.from_matrix(r[1:] @ r[:-1].transpose(0, 2, 1)).as_rotvec() * 30
    tilt = np.rad2deg(np.arccos(np.clip(r[:, 2, 2], -1., 1.)))
    coordinates = dict(
        source_xy_max_m=float(norm(dp[:, :2]).max()),
        source_z_max_m=float(abs(dp[:, 2]).max()),
        source_orientation_max_matrix_diff=float(abs(r-source_r).max()),
        cached_fk_xyz_max_m=float(norm(cache_p - positions).max()),
        cached_fk_rotation_max_matrix_diff=float(abs(cache_r-o.numpy()).max()),
        max_orthogonality_error=float(abs(r @ r.transpose(0, 2, 1) - np.eye(3)).max()),
        max_velocity_gradient_diff_mps=float(norm(y[:-1, 12:15] - np.gradient(y[:, :3], axis=0)[:-1] * 30).max()),
        max_omega_forward_diff_radps=float(norm(y[:-1, 15:18] - omega).max()),
        ankle_xy_rms_cm=float(np.sqrt(np.mean(norm(foot_xy)**2)) * 100),
        max_root_tilt_deg=float(tilt.max()),
        root_z_range_m=[float(y[:, 2].min()), float(y[:, 2].max())],
        end_xy_speed_from_final_interval_mps=float(norm(y[-1, :2]-y[-2, :2]) * 30),
    )
    assert np.isclose(qa['slip_mps'], speeds[mask].mean())
    return dict(
        name=row['name'], source_frames=[row['start'], row['end']], source_sha256=row['sha'],
        reference_sha256=row['hash'], coordinates=coordinates, qa=qa, joint_velocity_ratio=basic['velocity_fraction'],
        contact=dict(
            min_corner_m=float(low.min()), max_foot_height_m=low.max(axis=0).tolist(),
            both_above_cm=np.flatnonzero(low.min(axis=1) > .01).tolist(),
            source_both_above_cm=np.flatnonzero(source_low > .01).tolist(),
            source_2mm_ground_but_target_above_cm=np.flatnonzero((source_low <= .002) & (low.min(1) > .01)).tolist(),
            near_corner_intervals=int(mask.sum()), sliding_intervals=int(sliding.sum()),
            slip_p95_mps=float(np.quantile(speeds[mask], .95)), slip_peak_mps=float(speeds[mask].max()),
            slip_over_10cms_frame_ends=(np.flatnonzero(sliding.any(axis=(1, 2))) + 1).tolist()),
        collision_over_1mm=np.flatnonzero(arr['collision_mm'] > 1.).tolist(),
        feasible_count=int(arr['id_ok'].sum()),
        infeasible_frames=(np.flatnonzero(~arr['id_ok']) + 1).tolist(),
    )


def main():
    torch.set_num_threads(1)
    manifest = refs / 'manifest.json'
    prior_file = root / 'U3dance_eval/result.json'
    prior = json.loads(prior_file.read_text(encoding='utf8'))['metrics']
    rows = json.loads(manifest.read_text(encoding='utf8'))
    assert list(rows) == list(prior) == ['D01','D02','D03','D04']
    branches = [manifest, prior_file, RIG, ASSET, Path(__file__),
                Path(__file__).parent / 'src/u4_check.py', Path(__file__).parent / 'dance3_prepare.py']
    hashes = {p.relative_to(repo).as_posix(): digest(p) for p in branches}
    report = dict(
        inputs=hashes,
        method=[
            'Offline target audit, no simulation. Relative frame 0 is initialization. '
            'Geometry and slip cover frames 0..120 at 30 Hz. Dynamics uses 1..119. No final hold.',
            'Sole error uses the archived source_heights from dance3_prepare (200 skinned shoe vertices per side, '
            '3 mm allowance). Root and relative wrist checks use the original baked MMD source, '
            'rest-corrected lower-body orientation and common initial yaw/XY removal. '
            'Wrist errors are pelvis-relative, unlike U4 shoulder-relative scaled arms. '
            'Ankle XY is a proxy only; source and target joints need not coincide anatomically.',
            'Slip is horizontal speed of each target sole corner below 1 cm on consecutive frames. '
            'It does not measure actual contact forces. Both feet above 1 cm is not necessarily an error.',
            'Collision estimates use 87 unfiltered primitive pairs and flag penetration greater than 1 mm. '
            'These are not complete visible meshes or continuous collision tests.',
            'Dynamics is the original u4_check friction/torque LP screen. No internal contacts, '
            '8 N and 3 Nm tolerances. Frames with no sole corner at or below 1 cm fail by definition. '
            'The result neither certifies nor rules out executing a modified trajectory.',
            'Target-only warning thresholds: collision >1 mm, slip mean >0.1 m/s, sole RMS >2 cm, '
            'inverse dynamics feasible fraction <0.8, wrist RMS >8 cm, maximum root shift >10 cm.',
        ], clips={})
    for key, row in rows.items():
        with torch.no_grad():
            metrics = audit_clip(key, row, prior[key])
        report['clips'][key] = metrics
        print(key, metrics['qa'], metrics['coordinates'], flush=True)
    assert all(digest(repo/k) == v for k,v in hashes.items())
    assert all(digest(refs/(k+'.npz')) == row['hash'] for k,row in rows.items())
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if destination.exists():
        assert json.loads(destination.read_text(encoding='utf8')) == report, 'Existing report differs'
    else:
        with destination.open('x', encoding='utf8') as f:
            f.write(payload + '\n')
    assert json.loads(destination.read_text(encoding='utf8')) == report


if __name__ == '__main__':
    main()
