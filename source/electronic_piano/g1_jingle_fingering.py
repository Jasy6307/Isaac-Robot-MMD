"""Play Jingle Bells with five-finger positions and small wrist movements."""

from dataclasses import dataclass
from math import pi, sin

import numpy as np

from .g1_jingle import BEAT_SECONDS, JingleBellsPerformance, Strike, jingle_notes
from .g1_jingle_fingering_poses import FINGERING_POSES
from .g1_jingle_poses import LIFT_FROM_REST
from .g1_song import ARM_JOINTS, JointMotion
from .layout import KEYS, MIDI_FIRST


DIGITS = ("thumb", "index", "middle", "ring", "pinky")
_FINGER_JOINTS = ("thumb_cmc_yaw", "thumb_cmc_pitch", *(f"{digit}_mcp_pitch" for digit in DIGITS[1:]))
_IDLE = (0.18, 0.48, 0.12, 0.12, 0.12, 0.14)
_WHITE_CONTACT = 0.477

# PhysX note-on calibration for the piano scene's 1.3 rad/s four-finger drives.
_STRIKE_ADVANCE_SECONDS = {
    "left": {"thumb": 0.026, "middle": 0.016, "ring": 0.013, "pinky": 0.015},
    "right": {"thumb": 0.025, "index": 0.004, "middle": 0.028, "ring": 0.018, "pinky": 0.017},
}
_SHORT_REPEAT_ADVANCE_SECONDS = 0.004

# Left-hand positions for the introduction and each bar of the existing accompaniment.
_LEFT_POSITIONS = (
    "D3", "D3",
    "D3", "D3", "D3",
    "D3", "D3", "D3",
    "D3", "D3", "A3",
    "G3", "G3", "G3",
    "G3", "G3", "G3",
    "D3", "D3", "D3",
    "A3", "A3", "A3", "A3",
    "D3", "D3", "G3",
)


@dataclass(frozen=True)
class FingeredNote(Strike):
    position: str
    digit: str


def fingered_notes():
    positions = iter(_LEFT_POSITIONS)
    for note in jingle_notes():
        position = next(positions) if note.hand == "left" else "D5"
        pose = FINGERING_POSES[position][note.midi]
        yield FingeredNote(note.hand, note.midi, note.onset, note.beats, position, pose.digit)


def _finger_angles(digit, press, black, right_hand, *, short_repeat=False):
    ready = list(_IDLE)
    if digit == "thumb":
        ready[:2] = (0.15, 0.51)
        return ready, [press[0] + 0.006, press[1] - 0.006, *ready[2:]]
    if black:
        # Extend the surrounding fingers above the neighboring black keys.
        ring = 0.0 if right_hand else 0.015
        ready[2:] = (0.015, 0.015, ring, 0.015)
    index = DIGITS.index(digit) + 1
    # Raise the striking finger a little farther before the calibrated contact.
    if short_repeat:
        ready[index] = 0.125 if black else 0.250
    else:
        ready[index] = 0.085 if black else 0.195
    down = ready.copy()
    if black:
        down[index] = press[0] + (0.020 if short_repeat else 0.038)
    else:
        down[index] = _WHITE_CONTACT + (0.050 if right_hand else 0.037)
    return ready, down


def _ease(value):
    u = max(0.0, min(1.0, value))
    return u * u * (3.0 - 2.0 * u)


def _lerp(start, end, fraction):
    return start + (end - start) * fraction


@dataclass(frozen=True)
class _Transfer:
    start: float
    finish: float
    source: np.ndarray
    destination: np.ndarray
    source_lift: np.ndarray
    destination_lift: np.ndarray
    lift_scale: float

    def sample(self, elapsed):
        phase = (elapsed - self.start) / (self.finish - self.start)
        # Keep the lateral motion continuous through the crest of the lift.
        progress = _ease((phase - 0.12) / 0.76)
        lift = self.lift_scale * sin(pi * phase) ** 2
        return (_lerp(self.source, self.destination, progress)
                + lift * _lerp(self.source_lift, self.destination_lift, progress))


class _ArmMotion(JointMotion):
    def __init__(self, frames, transfers):
        super().__init__(frames)
        self.transfers = transfers

    def sample(self, elapsed):
        for move in self.transfers:
            if move.start <= elapsed <= move.finish:
                return move.sample(elapsed)
        return super().sample(elapsed)


@dataclass(frozen=True)
class _FingerPreparation:
    start: float
    finish: float
    joints: slice
    lifted_angles: tuple[float, ...]

    def apply(self, elapsed, angles):
        if self.start < elapsed < self.finish:
            weight = _ease((elapsed - self.start) / 0.09) * _ease((self.finish - elapsed) / 0.08)
            current = angles[self.joints]
            lifted = np.asarray(self.lifted_angles)
            if len(lifted) == 1:
                lifted = np.minimum(current, lifted)
            angles[self.joints] = _lerp(current, lifted, weight)


class _FingerMotion(JointMotion):
    def __init__(self, frames, preparations):
        super().__init__(frames)
        self.preparations = preparations

    def sample(self, elapsed):
        angles = super().sample(elapsed)
        for preparation in self.preparations:
            preparation.apply(elapsed, angles)
        return angles


def _prepare_fingers(following, black, right_hand):
    pose = FINGERING_POSES[following.position][following.midi]
    next_black = KEYS[following.midi - MIDI_FIRST].black
    ready, _ = _finger_angles(following.digit, pose.press, next_black, right_hand)
    fingers = _lerp(np.asarray(_IDLE), np.asarray(ready), 0.36)
    if black and not next_black:
        # Straighten the long fingers until the palm clears the higher key lane.
        fingers[2:] = np.minimum(fingers[2:], 0.07)
    return fingers


def _plan_hand(hand, notes, rest_arm, rest_fingers):
    lift_from_rest = LIFT_FROM_REST[hand]
    arm_frames = [(0.0, rest_arm), (0.24, lift_from_rest)]
    finger_frames = [(0.0, rest_fingers), (0.24, rest_fingers), (0.41, _IDLE)]
    transfers = []
    preparations = []
    previous = None
    previous_note = None
    right_hand = hand == "right"
    for index, note in enumerate(notes):
        following = notes[index + 1] if index + 1 < len(notes) else None
        pose = FINGERING_POSES[note.position][note.midi]
        black = KEYS[note.midi - MIDI_FIRST].black
        thumb = note.digit == "thumb"
        # Leave room for the key to return during the half-beat repetitions.
        short_repeat = any(other is not None and other.beats < 1
                           and (other.midi, other.position) == (note.midi, note.position)
                           for other in (previous_note, note, following))
        hover = np.asarray(pose.arm)
        pressed = np.asarray(pose.pressed_arm)
        if thumb:
            lead, attack = (0.174 if right_hand else 0.200), 0.155
        elif short_repeat:
            hover = _lerp(hover, pressed, 0.68 if right_hand else 0.48)
            lead, attack = (0.124, 0.099) if black else (0.122, 0.143)
        else:
            hover = _lerp(hover, pressed, 0.55 if right_hand else 0.36)
            lead, attack = (0.124, 0.093) if black else (0.129, 0.146)
        advance = _SHORT_REPEAT_ADVANCE_SECONDS if short_repeat else _STRIKE_ADVANCE_SECONDS[hand][note.digit]
        stroke = note.onset - advance
        down = stroke - lead
        release = stroke + (0.062 if note.beats < 1 else 0.105 + (note.beats - 1) * BEAT_SECONDS)
        lift_finger = 0.080 if note.beats < 1 else 0.105
        ready_angles, strike_angles = _finger_angles(note.digit, pose.press, black, right_hand, short_repeat=short_repeat)
        if previous_note is None or previous_note.digit != note.digit:
            # Only the incoming finger lifts while the preceding finger finishes its stroke.
            finger = DIGITS.index(note.digit) + 1
            joints = slice(0, 2) if thumb else slice(finger, finger + 1)
            lifted = (0.095, 0.55) if thumb else (0.040,)
            preparations.append(_FingerPreparation(down - 0.358, down - 0.112, joints, lifted))
        repeats = following is not None and (following.midi, following.position) == (note.midi, note.position)
        # Free a long finger before the hand moves deeper into the black-key lane.
        going_to_black = not black and not thumb and following is not None and KEYS[following.midi - MIDI_FIRST].black
        long_white_release = going_to_black and note.beats > 1
        finger_release = release
        settle = ready_angles if repeats else _IDLE
        if following is not None and not repeats:
            settle = _prepare_fingers(following, black, right_hand)
        if going_to_black:
            finger = DIGITS.index(note.digit) + 1
            finger_release -= 0.110 if long_white_release else 0.060
            settle[finger] = 0.015
            if long_white_release:
                strike_angles[finger] = _WHITE_CONTACT

        arrive = down + (0.012 if thumb or black else -0.022)
        if previous is None:
            arm_frames.extend(((max(0.42, arrive - 0.29), lift_from_rest),
                               (arrive - 0.071, pose.lifted_arm), (arrive, hover)))
        elif previous is not pose:
            leave = previous_release + (0.052 if previous_thumb else 0.065)
            arm_frames.append((leave, previous_hover))
            dx = abs(previous.palm[0] - pose.palm[0])
            dy = abs(previous.palm[1] - pose.palm[1])
            crosses_keys = dx > 0.04 or dy > 0.025 or black != previous_black
            thumb_reach = thumb and not previous_thumb and pose.palm[1] - previous.palm[1] > 0.020
            if crosses_keys or thumb_reach:
                lift_scale = 1.45 if dx > 0.090 else 0.95 if crosses_keys else 0.75
                transfers.append(_Transfer(leave, arrive, previous_hover, hover,
                                           np.asarray(previous.lifted_arm) - previous.arm,
                                           np.asarray(pose.lifted_arm) - pose.arm, lift_scale))
            arm_frames.append((arrive, hover))
        if thumb:
            follow = _lerp(hover, pressed, 0.19)
            arm_frames.extend(((stroke + 0.038, hover), (stroke + 0.075, follow),
                               (release, follow), (release + 0.048, hover)))
        else:
            wrist_lead, wrist_attack = (0.091, 0.001) if black else (0.066, 0.029)
            wrist_contact = stroke + wrist_attack
            arm_frames.extend(((stroke - wrist_lead, hover), (wrist_contact, pressed)))
            if not (short_repeat or long_white_release):
                # Finish the press with a small wrist follow-through as the key travels.
                pressed = _lerp(np.asarray(pose.arm), pressed, 1.13)
                follow_time = wrist_contact + min(0.050, 0.60 * (release - wrist_contact))
                arm_frames.append((follow_time, pressed))
            arm_frames.extend(((release, pressed), (release + 0.060, hover)))

        finger_frames.extend(((down, ready_angles), (down + attack, strike_angles),
                              (finger_release, strike_angles), (finger_release + lift_finger, settle)))
        previous, previous_release, previous_black = pose, release, black
        previous_hover, previous_thumb, previous_note = hover, thumb, note

    duration = JingleBellsPerformance.duration
    arm_frames.extend(((previous_release + 0.104, previous_hover), (previous_release + 0.22, previous.lifted_arm),
                       (duration - 0.42, lift_from_rest), (duration - 0.25, lift_from_rest),
                       (duration, rest_arm)))
    finger_frames.extend(((duration - 0.42, _IDLE), (duration - 0.25, rest_fingers), (duration, rest_fingers)))
    return _ArmMotion(arm_frames, transfers), _FingerMotion(finger_frames, preparations)


class FingeredJingleBellsPerformance:
    """Pre-shape each active finger before pressing, with a short wrist follow-through."""

    duration = JingleBellsPerformance.duration

    def __init__(self, names, rest, start):
        self.start = start
        self.rest = rest
        self.motions = []
        notes = list(fingered_notes())
        for hand, prefix in (("left", "lh"), ("right", "rh")):
            hand_notes = [note for note in notes if note.hand == hand]
            arm = [names.index(f"{hand}_{joint}_joint") for joint in ARM_JOINTS]
            fingers = [names.index(f"{prefix}_{joint}") for joint in _FINGER_JOINTS]
            arm_motion, finger_motion = _plan_hand(hand, hand_notes, rest[arm], rest[fingers])
            self.motions.extend(((arm, arm_motion), (fingers, finger_motion)))

    def sample(self, now):
        elapsed = now - self.start
        targets = self.rest.copy()
        for joints, motion in self.motions:
            targets[joints] = motion.sample(elapsed)
        return targets

    def is_finished(self, now):
        return now >= self.start + self.duration
