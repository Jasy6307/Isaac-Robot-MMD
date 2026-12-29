"""Physical layout and note identities shared by the asset and its player."""

from dataclasses import dataclass


MODEL_NAME = "Aster 61"
MODEL_PRIM = "Aster61"
MIDI_FIRST = 36
MIDI_LAST = 96
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEY_PITCH = 0.0234
KEYBED_WIDTH = 36 * KEY_PITCH
WHITE_FRONT = -0.128
WHITE_NOTCH = -0.053
BLACK_FRONT = -0.049
KEY_REAR = 0.0428
HINGE_Y = 0.054
WHITE_TOP = 0.0515
BLACK_TOP = 0.0685
RETURN_ANGLE = -0.25


def note_name(midi):
    return f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}"


@dataclass(frozen=True)
class Key:
    midi: int
    x: float
    black: bool
    rear_left: float
    rear_right: float

    @property
    def prim_name(self):
        return f"Key_{self.midi:03d}"

    @property
    def limit(self):
        return 3.7 if self.black else 2.85


def _layout():
    black_offsets = {1: -0.0011, 3: 0.0011, 6: -0.0010, 8: 0.0, 10: 0.0010}
    centers = {}
    white_index = 0
    for midi in range(MIDI_FIRST, MIDI_LAST + 1):
        pitch_class = midi % 12
        if pitch_class in black_offsets:
            centers[midi] = -KEYBED_WIDTH / 2 + white_index * KEY_PITCH + black_offsets[pitch_class]
        else:
            centers[midi] = -KEYBED_WIDTH / 2 + (white_index + 0.5) * KEY_PITCH
            white_index += 1

    for midi, x in centers.items():
        black = midi % 12 in black_offsets
        left, right = -KEY_PITCH / 2 + 0.00048, KEY_PITCH / 2 - 0.00048
        if (midi - 1) % 12 in black_offsets and midi - 1 in centers:
            left = centers[midi - 1] - x + 0.0072
        if (midi + 1) % 12 in black_offsets and midi + 1 in centers:
            right = centers[midi + 1] - x - 0.0072
        yield Key(midi, x, black, left, right)


KEYS = tuple(_layout())
