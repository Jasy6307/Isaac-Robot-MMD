"""Finger and wrist trajectories for the O30 version of Jingle Bells."""

from dataclasses import dataclass, replace
from functools import cache
import json
from pathlib import Path

import numpy as np

from .g1_jingle import BEAT_SECONDS, FIRST_NOTE, JingleBellsPerformance
from .g1_jingle_fingering import DIGITS, _ArmMotion, _Transfer, _ease, fingered_notes as o6_fingered_notes
from .g1_song import ARM_JOINTS, JointMotion


_PREFIX = {"left": "lh", "right": "rh"}
# Scale the wrist follow-through and matching fingertip preload on strokes
# where the key rose before release. Entries use hand, MIDI pitch, score beat.
_WRIST_FOLLOW_SCALE = {
    ("left", 50, 0): .38,
    ("left", 57, 1): .54,
    ("left", 50, 2): .61,
    ("left", 57, 4): .54,
    ("left", 54, 5): .46,
    ("left", 50, 6): .61,
    ("left", 57, 8): .45,
    ("left", 54, 9): .42,
    ("left", 50, 10): .61,
    ("left", 62, 14): .44,
    ("left", 57, 16): .28,
    ("left", 62, 17): .59,
    ("left", 55, 18): .62,
    ("left", 59, 20): .29,
    ("left", 62, 21): .55,
    ("left", 50, 22): .61,
    ("left", 54, 24): .31,
    ("left", 57, 26): .41,
    ("left", 61, 27): .29,
    ("left", 64, 28): .52,
    ("left", 50, 30): .61,
    ("left", 57, 32): .54,
    ("left", 62, 33): .51,
    ("right", 78, 2): .39,
    ("right", 78, 3): .28,
    ("right", 78, 4): .43,
    ("right", 78, 6): .27,
    ("right", 78, 7): .27,
    ("right", 78, 8): .45,
    ("right", 78, 10): .27,
    ("right", 81, 11): .40,
    ("right", 74, 12): .60,
    ("right", 76, 13): .32,
    ("right", 78, 14): .44,
    ("right", 79, 18): .35,
    ("right", 79, 19): .29,
    ("right", 79, 20): .29,
    ("right", 79, 21): .28,
    ("right", 79, 22): .28,
    ("right", 81, 26): .44,
    ("right", 81, 27): .39,
    ("right", 79, 28): .33,
}


def fingered_notes():
    first_c_sharp = True
    for note in o6_fingered_notes():
        # The longer O30 index reaches the first left-hand C# from the preceding A.
        if note.midi == 61 and first_c_sharp:
            note = replace(note, digit="index")
            first_c_sharp = False
        yield note


def pose_key(note):
    return f"{note.position}/{note.midi}/{note.digit}"


@cache
def calibration():
    path = Path(__file__).with_name("g1_o30_fingering.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    poses = {key: {kind: np.asarray(values) for kind, values in pose.items()}
             for key, pose in data["strikes"].items()}
    return poses, data["joint_names"], data["advance_seconds"]


@dataclass(frozen=True)
class _PreLift:
    start: float
    raised: float
    lower_at: float
    finish: float
    joints: slice
    delta: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def apply(self, elapsed, angles):
        if self.start < elapsed < self.finish:
            weight = (_ease((elapsed - self.start) / (self.raised - self.start))
                      * _ease((self.finish - elapsed) / (self.finish - self.lower_at)))
            angles[self.joints] = np.clip(angles[self.joints] + weight * self.delta, self.lower, self.upper)


class _FingerMotion(JointMotion):
    def __init__(self, frames, lifts):
        super().__init__(frames)
        self.lifts = lifts

    def sample(self, elapsed):
        angles = super().sample(elapsed)
        for lift in self.lifts:
            lift.apply(elapsed, angles)
        return angles


def _plan_hand(notes, poses, advances, rest_arm, rest_fingers):
    arm = [(0., rest_arm)]
    fingers = [(0., rest_fingers)]
    transfers = []
    lifts = []
    previous = None
    for index, (note, advance) in enumerate(zip(notes, advances, strict=True)):
        pose = poses[pose_key(note)]
        strike = note.onset - advance
        short = note.beats < 1 or (index and notes[index - 1].beats < 1)
        attack, bottom = (strike - .118, strike + .032) if short else (strike - .147, strike + .011)
        following = notes[index + 1] if index + 1 < len(notes) else None
        rapid = short or (following is not None and following.beats < 1)
        next_pose = poses[pose_key(following)] if following else pose
        long_reach = np.linalg.norm(next_pose["palm"][:2] - pose["palm"][:2]) >= .091
        upcoming_thumb = following is not None and following.digit == "thumb" and note.digit == "index"
        lift_early = long_reach or upcoming_thumb
        release_delay = (.047 if note.beats < 1 else (.026 if long_reach else .041 if lift_early else .086)
                         + (note.beats - 1) * BEAT_SECONDS)
        release = max(bottom + .014, note.onset + release_delay)
        clear = release + (.071 if lift_early else .082)
        if previous is None:
            arm.append((attack - .235, pose["lift"]))
            prepare = attack - .081
        elif previous is not pose:
            drift = np.linalg.norm(pose["palm"][:2] - previous["palm"][:2])
            lift_scale = min(1.30, .64 + 5.2 * drift)
            settle = .066 if drift >= .091 else .055 if note.digit == "thumb" and notes[index - 1].digit == "index" else 0.
            arrive = min(attack, max(last_clear + .055, attack - settle))
            arrival = pose["hover"]
            if drift >= .091:
                arrival = arrival + .25 * (pose["lift"] - arrival)
            transfers.append(_Transfer(last_clear, arrive, previous["hover"], arrival,
                                       previous["lift"] - previous["hover"], pose["lift"] - arrival, lift_scale))
            if arrive < attack:
                arm.append((arrive, arrival))
            prepare = max(last_clear + .014, attack - .072)
        else:
            prepare = max(last_clear + .01, attack - .084)
        if attack - prepare > .045:
            fingers.append((prepare, pose["lifted"]))
        if not rapid:
            switching = index == 0 or notes[index - 1].digit != note.digit
            start = attack - (.24 if switching else .18)
            if not switching:
                start = max(start, last_clear + .01)
            if start < attack - .13:
                digit = 4 * DIGITS.index(note.digit)
                lifts.append(_PreLift(start, attack - .107, attack - .079, attack - .009,
                                      slice(digit, digit + 4), pose["prelift"] * (1. if switching else .72),
                                      pose["prelift_lower"], pose["prelift_upper"]))
        arm.extend(((attack, pose["hover"]), (bottom, pose["down"])))
        fingers.extend(((attack, pose["ready"]), (bottom, pose["pressed"])))
        held = pose["down"]
        pressure = pose["pressed"]
        follow_start = max(bottom, note.onset + .025)
        if not (rapid or lift_early) and release - follow_start >= .044:
            # Add the wrist motion after the finger establishes contact with the key.
            if follow_start > bottom:
                arm.append((follow_start, held))
            beat = round((note.onset - FIRST_NOTE) / BEAT_SECONDS)
            follow_scale = _WRIST_FOLLOW_SCALE.get((note.hand, note.midi, beat), 1.)
            held = held + follow_scale * (pose["follow"] - held)
            arm.append((min(follow_start + .064, release - .008), held))
            # Lead the wrist with a small pad preload to counteract tracking lag.
            preload_start = max(bottom, note.onset + .010)
            if preload_start > bottom:
                fingers.append((preload_start, pressure))
            peak = follow_start + .028
            pressure = pose["hold_pressure"] + follow_scale * (pose["follow_pressure"] - pose["hold_pressure"])
            fingers.append((peak, pressure))
            if release > peak + .085:
                fingers.append((peak + .032, pressure))
                pressure = pose["hold_pressure"]
                fingers.append((peak + .080, pressure))
        elif not rapid and release - bottom > .11:
            pressure = pose["hold_pressure"]
            fingers.append((bottom + .055, pressure))
        arm.extend(((release, held), (clear, pose["hover"])))
        fingers.extend(((release, pressure), (clear, pose["ready"])))
        previous, last_clear = pose, clear
    duration = JingleBellsPerformance.duration
    arm.extend(((last_clear + .19, previous["lift"]), (duration, rest_arm)))
    fingers.append((duration, rest_fingers))
    return _ArmMotion(arm, transfers), _FingerMotion(fingers, lifts)


class O30JingleBellsPerformance:
    duration = JingleBellsPerformance.duration

    def __init__(self, names, rest, start):
        self.start, self.rest = start, rest
        self.motions = []
        poses, joint_names, advances = calibration()
        notes = list(fingered_notes())
        for hand, prefix in _PREFIX.items():
            arm = [names.index(f"{hand}_{joint}_joint") for joint in ARM_JOINTS]
            fingers = [names.index(f"{prefix}_o30_{joint}") for joint in joint_names[hand]]
            hand_notes = [note for note in notes if note.hand == hand]
            arm_motion, finger_motion = _plan_hand(hand_notes, poses, advances[hand], rest[arm], rest[fingers])
            self.motions.extend(((arm, arm_motion), (fingers, finger_motion)))

    def sample(self, now):
        targets = self.rest.copy()
        for indices, motion in self.motions:
            targets[indices] = motion.sample(now - self.start)
        return targets

    def is_finished(self, now):
        return now >= self.start + self.duration
