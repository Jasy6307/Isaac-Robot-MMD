"""Joint trajectories for the seated G1+ playing Twinkle, Twinkle, Little Star."""

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np


ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
BEAT_SECONDS = 0.95
FIRST_NOTE = 1.25
_OPENING = ((60, 1), (60, 1), (67, 1), (67, 1), (69, 1), (69, 1), (67, 2),
            (65, 1), (65, 1), (64, 1), (64, 1), (62, 1), (62, 1), (60, 2))
_MIDDLE = ((67, 1), (67, 1), (65, 1), (65, 1), (64, 1), (64, 1), (62, 2))
TWINKLE = _OPENING + _MIDDLE + _MIDDLE + _OPENING

# Wrist and arm angles in the lowered Aster 61 scene, fitted to the O6 pad on each key.
LEFT_POSES = {
    60: (-0.3537141, 0.1610312, -0.3822703, -0.3702687, 1.6063149, 0.4968050, -0.7287204),
    62: (-0.4337151, 0.1747372, -0.5542347, -0.3144774, 1.6338599, 0.6821541, -0.7506866),
    64: (-0.5429687, 0.1834894, -0.7328558, -0.2380819, 1.6339181, 0.8825689, -0.7763106),
    65: (-0.6767114, 0.1752694, -0.9130080, -0.1440341, 1.5976881, 1.0879634, -0.7976746),
    67: (-0.8048044, 0.1292793, -1.0598486, -0.0375292, 1.5325044, 1.2548889, -0.7986636),
    69: (-0.8999159, 0.0456995, -1.1461052, 0.0782179, 1.4532736, 1.3545793, -0.7665745),
}
# Measured from the start of the finger drive to the key's note-on threshold.
CONTACT_DELAY = {60: 0.262, 62: 0.262, 64: 0.258, 65: 0.254, 67: 0.252, 69: 0.253}
# Advance the lift as well to preserve the time available for moving between keys.
_RELEASE_ADVANCE = 0.083


@dataclass(frozen=True)
class Note:
    midi: int
    onset: float
    beats: int


def twinkle_notes():
    beat_index = 0
    for midi, beats in TWINKLE:
        yield Note(midi, FIRST_NOTE + beat_index * BEAT_SECONDS, beats)
        beat_index += beats


class JointMotion:
    def __init__(self, frames):
        self.times, self.angles = zip(*frames, strict=True)
        self.angles = np.asarray(self.angles, dtype=np.float32)
        if any(a >= b for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Motion keyframes must have increasing times")

    def sample(self, elapsed):
        i = min(len(self.times) - 2, max(0, bisect_right(self.times, elapsed) - 1))
        u = max(0.0, min(1.0, (elapsed - self.times[i]) / (self.times[i + 1] - self.times[i])))
        fraction = u * u * (3.0 - 2.0 * u)
        return self.angles[i] + (self.angles[i + 1] - self.angles[i]) * fraction


class TwinklePerformance:
    """Move the left wrist between notes and flex its index finger to strike."""

    duration = FIRST_NOTE + sum(beats for _, beats in TWINKLE) * BEAT_SECONDS + 0.70

    def __init__(self, names, rest, start):
        self.start = start
        self.rest = rest
        arm = [names.index(f"left_{joint}_joint") for joint in ARM_JOINTS]
        index = names.index("lh_index_mcp_pitch")
        resting_finger = rest[index]
        arm_frames = [(0.0, rest[arm])]
        finger_frames = [(0.0, resting_finger)]
        previous_release = None
        for note in twinkle_notes():
            down = note.onset - CONTACT_DELAY[note.midi]
            release = note.onset + 0.21 + (note.beats - 1) * BEAT_SECONDS - _RELEASE_ADVANCE
            new_pose = LEFT_POSES[note.midi]
            if previous_release is None:
                arm_frames.append((0.84, new_pose))
            elif arm_frames[-1][1] != new_pose:
                move = max(previous_release + 0.245, down - 0.34)
                arm_frames.extend(((move, arm_frames[-1][1]), (down - 0.045, new_pose)))
            finger_frames.extend(((down, resting_finger), (down + 0.285, 0.590),
                                  (release, 0.590), (release + 0.25, resting_finger)))
            previous_release = release
        arm_frames.extend(((self.duration - 0.62, arm_frames[-1][1]), (self.duration, rest[arm])))
        self.motions = ((arm, JointMotion(arm_frames)), (index, JointMotion(finger_frames)))

    def sample(self, now):
        time = now - self.start
        targets = self.rest.copy()
        for indices, motion in self.motions:
            targets[indices] = motion.sample(time)
        return targets

    def is_finished(self, now):
        return now >= self.start + self.duration
