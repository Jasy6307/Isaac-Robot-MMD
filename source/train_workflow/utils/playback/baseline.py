"""G1 replay T-pose defaults shared by Isaac Lab and offline motion tools."""

import re

import numpy as np

G1_TPOSE_ROOT_POS = (0.0, 0.0, 0.76)
_HALF_YAW = 2 ** -0.5
G1_TPOSE_ROOT_QUAT_WXYZ = (_HALF_YAW, 0, 0, _HALF_YAW)
# Preserve the precision of the original replay config and legacy H5 fallback.
G1_TPOSE_ROOT_QUAT_XYZW = (0, 0, round(_HALF_YAW, 4), round(_HALF_YAW, 4))
LEGACY_H5_ROOT_QUAT_WXYZ = (round(_HALF_YAW, 8), 0, 0, round(_HALF_YAW, 8))

G1_TPOSE_JOINT_POS = {
    ".*_hip_pitch_joint": 0.0,
    ".*_knee_joint": 0.0,
    ".*_ankle_pitch_joint": 0.0,
    ".*_ankle_roll_joint": 0.0,
    ".*_hip_roll_joint": 0.0,
    ".*_hip_yaw_joint": 0.0,
    "waist_.*_joint": 0.0,
    "left_shoulder_pitch_joint": 0,
    "left_shoulder_roll_joint": 1.047,
    "left_shoulder_yaw_joint": 0,
    "left_elbow_joint": 1.5708,
    "left_wrist_.*_joint": 0.0,
    "right_shoulder_pitch_joint": 0,
    "right_shoulder_roll_joint": -1.047,
    "right_shoulder_yaw_joint": 0,
    "right_elbow_joint": 1.5708,
    "right_wrist_.*_joint": 0.0,
    ".*_index_.*": 0.0,
    ".*_middle_.*": 0.0,
    ".*_thumb_.*": 0.0,
}


def playback_baseline(names, *, attrs=None, joint_pos=G1_TPOSE_JOINT_POS) -> np.ndarray:
    """Read the recorded H5 baseline, or resolve the ordered T-pose joint patterns."""
    recorded = attrs.get("record_baseline_joint_pos") if attrs is not None else None
    if recorded is not None:
        return np.asarray(recorded)
    return np.array([
        next((value for pattern, value in joint_pos.items() if re.fullmatch(pattern, name)), 0.0)
        for name in names
    ], dtype=np.float32)
