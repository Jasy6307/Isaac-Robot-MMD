"""Explicit H5 motion boundaries for the repaired-grounding pipeline."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import h5py
import numpy as np
from source.train_workflow.utils.format.hdf5 import (
    continuous_quaternions, edit_hdf5_motion, read_joint_channels, read_root_deltas, world_root_rotation,
)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass
class Motion:
    path: Path
    names: list[str]
    delta: np.ndarray
    baseline: np.ndarray
    root_pos: np.ndarray
    root_rot: np.ndarray
    fps: float

    @property
    def q(self):
        return self.delta + self.baseline


def read_motion(path, frames=None):
    path = Path(path).resolve()
    with h5py.File(path) as stream:
        total = len(stream['joint_pos_delta'])
        count = total if frames is None else frames
        if not 2 <= count <= total:
            raise ValueError('Expected 2..input frame count')
        names, delta, fps = read_joint_channels(stream, slice(count))
        baseline = np.asarray(stream.attrs['record_baseline_joint_pos'])
        root_delta, quat = read_root_deltas(stream, slice(count))
        root = root_delta + stream.attrs['record_root_anchor_pos']
        rotation = world_root_rotation(quat, stream.attrs['record_root_anchor_quat_wxyz']).as_matrix()
    if not np.isfinite(fps) or fps <= 0 or len(set(names)) != len(names):
        raise ValueError('Invalid motion timing or joint names')
    if delta.shape != (count, len(names)) or baseline.shape != (len(names),) or root.shape != (count, 3):
        raise ValueError('Incompatible motion channels')
    if not all(np.isfinite(x).all() for x in (delta, baseline, root, rotation)):
        raise ValueError('Nonfinite motion')
    return Motion(path, names, delta, baseline, root, rotation, fps)


def write_motion(reference, output, delta, *, root_pos=None, root_rot=None, attributes=None):
    """Create exclusively, preserving all unchanged channels byte-for-byte as arrays.

    Root data is copied without re-encoding for collision/smoothing outputs.
    Publication callers must validate the encoded delta, not only absolute q.
    """
    output = Path(output)
    delta = np.asarray(delta)
    if delta.shape != reference.delta.shape or not np.isfinite(delta).all():
        raise ValueError('Invalid output joint channels')
    for value, shape in ((root_pos, reference.root_pos.shape), (root_rot, reference.root_rot.shape)):
        if value is not None and (np.shape(value) != shape or not np.isfinite(value).all()):
            raise ValueError('Invalid output root channels')
    count = len(reference.delta)
    reference_hash = sha256(reference.path)
    with edit_hdf5_motion(reference.path, output, frames=count) as target:
        for key in list(target.attrs):
            if key.startswith('collision_') or key in ('without_collision_validated', 'arm_motion_validated'):
                del target.attrs[key]
        target['joint_pos_delta'][:] = delta
        if root_pos is not None:
            target['root_pos_delta'][:] = root_pos - target.attrs['record_root_anchor_pos']
        if root_rot is not None:
            target['root_quat_delta_wxyz'][:] = continuous_quaternions(
                root_rot, target.attrs['record_root_anchor_quat_wxyz'])
        target.attrs['grounding_protocol'] = 'source-sole-fixed-root-v1'
        target.attrs['grounding_reference_sha256'] = reference_hash
        target.attrs['clip_end_seconds'] = count / reference.fps
        if attributes:
            target.attrs.update(attributes)
