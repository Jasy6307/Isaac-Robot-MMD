"""Read-only BVH orientation channels for U4.4.3a. Requires NumPy and SciPy.

extract(row) takes a DictReader row of unique.csv. All arrays follow the *whole*
normalized clip, including source cuts / corrected rates. Slice exactly as p.
Compose Rz(hip_heading) @ Rx(tilt[:,0]) @ Ry(tilt[:,1]). The two twist
columns are soft targets for Anon q[15],q[28] about elbow -> wrist. Angles
are in radians, before feasibility projection. Give invalid values zero
weight; their numeric zeros are placeholders, not observations.
"""
import hashlib
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation


FULL = Path(__file__).resolve().parents[2] / 'output/mocap_full_20261229'
JOINT = re.compile(
    r'(?:ROOT|JOINT)\s+(\S+)\s*\{\s*OFFSET\s+(\S+)\s+(\S+)\s+(\S+)'
    r'\s+CHANNELS\s+(\d+)\s+([^\r\n]+)')


def _read(row):
    raw = (FULL / row['BVH相对路径']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row['SHA256'].lower():
        raise ValueError('Source SHA256 mismatch')
    head, motion = raw.decode('ascii').split('MOTION')
    columns, offsets, k = {}, {}, 0
    for name, x, y, z, count, order in JOINT.findall(head):
        channels = order.split()
        k += int(count)
        if len(channels) != int(count) or name in columns:
            raise ValueError('Invalid BVH channels for ' + name)
        if sorted(channels[-3:]) != ['Xrotation', 'Yrotation', 'Zrotation']:
            raise ValueError('Expected three rotational channels for ' + name)
        columns[name] = (slice(k-3, k), ''.join(a[0] for a in channels[-3:]))
        offsets[name] = np.array([x, y, z], dtype=float)
    frames, _, values = motion.strip().split('\n', 2)
    n = int(row['源帧数'])
    if int(frames.split(':')[1]) != n or not k:
        raise ValueError('BVH / CSV frame mismatch or invalid hierarchy')
    a = np.fromstring(values, sep=' ').reshape(n, k)
    # The corrected CMU 60 Hz entries override their BVH frame time.
    first, stop, fps = (int(row[f]) for f in ['源帧起点', '源帧终点不含', '源帧频'])
    if fps not in (30, 60, 120) or not 0 <= first < stop <= n:
        raise ValueError('Unsupported timing')
    stride = fps // 30
    indices = np.arange(first, stop, stride)
    with np.load(FULL / row['归一化相对路径'], allow_pickle=False) as norm:
        if not np.array_equal(indices, norm['source_indices']):
            raise ValueError('Normalized frame mismatch')
        p = norm['p'].astype(float)
    a = a[first:stop]
    if len(p) != len(indices) or len(p) != int(row['30Hz点数']):
        raise ValueError('Length mismatch')
    if not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError('Nonfinite input')

    def local(name):
        sl, order = columns[name]
        return Rotation.from_euler(order, a[:, sl], degrees=True)

    return local, offsets, p, stride


def _axial(rot, axis):
    # Quaternion factorization q = swing * twist. Projection degenerates
    # when a 180 degree swing turns the bone onto its opposite direction.
    q = rot.as_quat()
    a, w = q[:, :3] @ axis, q[:, 3]
    twist = np.arctan2(2*a*w, w*w-a*a)
    swing = 2*np.arccos(np.minimum(np.hypot(a, w), 1.))
    return twist, swing


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def extract(row):
    dataset = row['动作库']
    if dataset not in ('CMU', '100STYLE'):
        raise ValueError('Unknown BVH convention')
    cmu = dataset == 'CMU'
    local, offsets, p, stride = _read(row)
    n = len(p)

    def sample(x):
        if cmu or stride == 1 or len(x) == 1:
            return x[::stride]
        return resample_poly(x, 1, stride, axis=0, padtype='line')

    def sample_angle(x):
        return np.arctan2(sample(np.sin(x)), sample(np.cos(x)))

    # Both source coordinate systems have (forward, left, up) = (Z,X,Y).
    # Conjugate, do not merely permute Euler components. Rx precedes Ry
    # so projected local +Y matches the existing hip-based heading.
    order = [2, 0, 1]
    root = local('Hips').as_matrix()[:, order, :][:, :, order]
    lateral = _unit(p[:, 3] - p[:, 10])
    expected = _unit(sample(root[:, :, 1]))
    err = 2*np.arcsin(np.minimum(np.linalg.norm(lateral-expected, axis=1)/2, 1.))
    roll = np.arcsin(root[:, 2, 1].clip(-1., 1.))
    pitch = np.arctan2(-root[:, 2, 0], root[:, 2, 2])
    tilt = sample_angle(np.column_stack([roll, pitch]))
    tilt_valid = (err < np.deg2rad(2)) & (root[::stride, 2, 2] > .1)
    tilt[~tilt_valid] = 0.
    info = dict(source=dataset, key=row['编号'], sha256=row['SHA256'],
                n=n, fps=int(row['源帧频']), units='radians',
                tilt_order='Rz(yaw) @ Rx(roll) @ Ry(pitch)',
                hip_axis_error_deg_p95=float(np.rad2deg(np.percentile(err, 95))),
                tilt_valid_fraction=float(tilt_valid.mean()),
                tilt_invalid='hip-axis disagreement >=2 deg or up projection <=0.1',
                twist_source='Hand axial proxy' if cmu else 'Elbow swing-twist',
                twist={})
    twist = np.zeros((n, 2))
    twist_valid = np.zeros((n, 2), dtype=bool)
    for j, side in enumerate(('Left', 'Right')):
        elbow = side + ('ForeArm' if cmu else 'Elbow')
        wrist = side + ('Hand' if cmu else 'Wrist')
        report = info['twist'][side] = dict(valid_fraction=0.)
        if elbow not in offsets or wrist not in offsets:
            report['unavailable'] = 'missing joint'
            continue
        axis = _unit(offsets[wrist])
        if (1-2*j)*axis[0] < .999:
            report['unavailable'] = 'unexpected longitudinal axis'
            continue
        angle, swing = _axial(local(elbow), axis)
        report['axis'] = axis.tolist()
        good = swing < np.deg2rad(150)
        report['singular_frames_raw'] = int((~good).sum())
        if cmu:
            # CMU's ForeArm ZYX X value includes elbow swing. For the
            # supported convention the net twist at ForeArm is zero and
            # axial motion lives on Hand. Refuse to add unrelated signals.
            hand, residual = _axial(local(wrist), axis)
            report['forearm_twist_abs_deg_p95'] = float(np.rad2deg(np.percentile(abs(angle), 95)))
            report['hand_swing_deg_p95'] = float(np.rad2deg(np.percentile(residual, 95)))
            pure = (abs(angle) < np.deg2rad(2)) & (residual < np.deg2rad(2))
            report['ambiguous_frames_raw'] = int((~pure).sum())
            good &= pure
            angle = hand
        if not good.any() or np.ptp(np.unwrap(angle[good])) < 1.e-4:
            report['unavailable'] = 'no identifiable varying axial signal'
            continue
        value = sample_angle(angle)
        valid = good[::stride].copy()
        # Avoid interpolating or fitting a discontinuous signed angle at pi.
        jump = np.abs(np.diff(value)) > np.pi
        valid[1:] &= ~jump
        valid[:-1] &= ~jump
        twist[valid, j] = value[valid]
        twist_valid[:, j] = valid
        report.update(valid_fraction=float(valid.mean()), branch_crossings=int(jump.sum()))
    return dict(tilt=tilt, tilt_valid=tilt_valid, twist=twist,
                twist_valid=twist_valid, info=info)
