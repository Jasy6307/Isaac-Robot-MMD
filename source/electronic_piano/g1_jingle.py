"""D-major Jingle Bells refrain for the seated G1+'s two O6 index fingers."""

from dataclasses import dataclass

from .g1_jingle_poses import LIFT_FROM_REST, STROKES
from .g1_song import ARM_JOINTS, JointMotion
from .layout import KEYS, MIDI_FIRST


TEMPO = 112
BEAT_SECONDS = 60.0 / TEMPO
FIRST_NOTE = 0.92
INTRO_BEATS = 2
_BELLS = ((78, 1), (78, 1), (78, 2))
_MELODY = (
    *_BELLS, *_BELLS,
    (78, 1), (81, 1), (74, 1), (76, 1), (78, 4),
    (79, 1), (79, 1), (79, 1), (79, 1),
    (79, 1), (78, 1), (78, 0.5), (78, 0.5), (78, 1),
    (81, 1), (81, 1), (79, 1), (76, 1), (74, 4),
)
_BASS = (
    (50, 1), (57, 1),
    (50, 2), (57, 1), (54, 1),
    (50, 2), (57, 1), (54, 1),
    (50, 2), (57, 1), (61, 1),
    (62, 2), (57, 1), (62, 1),
    (55, 2), (59, 1), (62, 1),
    (50, 2), (54, 1), (57, 1),
    (57, 1), (61, 1), (64, 1), (61, 1),
    (50, 2), (57, 1), (62, 1),
)

_INDEX_CURVE = 0.365
_THUMB_CURVE = (0.05, 0.47)


@dataclass(frozen=True)
class Strike:
    hand: str
    midi: int
    onset: float
    beats: float


def _hand_notes(hand, score, lead_in=0):
    beat = lead_in
    for midi, beats in score:
        yield Strike(hand, midi, FIRST_NOTE + beat * BEAT_SECONDS, beats)
        beat += beats


def jingle_notes():
    return sorted((*_hand_notes("left", _BASS), *_hand_notes("right", _MELODY, INTRO_BEATS)),
                  key=lambda note: (note.onset, note.midi))


class JingleBellsPerformance:
    """Lift the fingertips over the keys before moving between pitches."""

    duration = FIRST_NOTE + sum(beats for _, beats in _BASS) * BEAT_SECONDS + 0.80

    def __init__(self, names, rest, start):
        self.start = start
        self.rest = rest
        notes = jingle_notes()
        self.motions = []
        for hand, prefix in (("left", "lh"), ("right", "rh")):
            arm = [names.index(f"{hand}_{joint}_joint") for joint in ARM_JOINTS]
            fingers = [names.index(f"{prefix}_{joint}") for joint in
                       ("index_mcp_pitch", "thumb_cmc_yaw", "thumb_cmc_pitch")]
            escape = LIFT_FROM_REST[hand]
            poses = STROKES[hand]
            arm_frames = [(0.0, rest[arm]), (0.26, escape)]
            hand_notes = [note for note in notes if note.hand == hand]
            previous = None
            for i, note in enumerate(hand_notes):
                carry, ready, strike = poses[note.midi]
                # The measured time to reach the note-on threshold depends on the key height.
                black = KEYS[note.midi - MIDI_FIRST].black
                down = note.onset - (0.098 if black else 0.102)
                release = note.onset + (0.070 if note.beats < 1.0 else 0.115 + (note.beats - 1) * BEAT_SECONDS)
                if previous is None:
                    arm_frames.extend(((down - 0.32, escape), (down - 0.055, carry)))
                elif previous != note.midi:
                    arm_frames.append((down - 0.055, carry))
                repeats = i + 1 < len(hand_notes) and hand_notes[i + 1].midi == note.midi
                arm_frames.extend(((down, ready), (down + 0.108, strike), (release, strike),
                                   (release + 0.078, ready if repeats else carry)))
                previous = note.midi
            arm_frames.extend(((self.duration - 0.43, escape), (self.duration - 0.26, escape),
                               (self.duration, rest[arm])))
            curled = (_INDEX_CURVE, *_THUMB_CURVE)
            finger_frames = [(0.0, rest[fingers]), (0.26, rest[fingers]), (0.46, curled),
                             (self.duration - 0.43, curled), (self.duration - 0.26, rest[fingers]),
                             (self.duration, rest[fingers])]
            self.motions.extend(((arm, JointMotion(arm_frames)), (fingers, JointMotion(finger_frames))))

    def sample(self, now):
        elapsed = now - self.start
        targets = self.rest.copy()
        for indices, motion in self.motions:
            targets[indices] = motion.sample(elapsed)
        return targets

    def is_finished(self, now):
        return now >= self.start + self.duration
