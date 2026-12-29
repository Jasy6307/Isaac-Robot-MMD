"""Velocity-sensitive, polyphonic piano playback through the desktop audio output."""

from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from .layout import MIDI_FIRST, MIDI_LAST, MODEL_NAME


SAMPLE_RATE = 48_000
DEFAULT_TIMBRE = "acoustic-grand"
GRAND_SAMPLES = Path(__file__).resolve().parents[2] / "assets/electronic_piano/salamander_grand/stereo_48k.npz"


@lru_cache(maxsize=1)
def _grand_samples():
    with np.load(GRAND_SAMPLES, allow_pickle=False) as bank:
        if int(bank["sample_rate"]) != SAMPLE_RATE:
            raise ValueError(f"Unexpected sample rate in {GRAND_SAMPLES}")
        return {int(name): bank[name] for name in bank.files if name != "sample_rate"}


def _acoustic_grand_note(midi):
    bank = _grand_samples()
    root = min(bank, key=lambda note: abs(note - midi))
    sample = bank[root]
    ratio = 2 ** ((midi - root) / 12)
    relative_pitch = np.clip((midi - MIDI_FIRST) / (MIDI_LAST - MIDI_FIRST), 0., 1.)
    frames = min(round(SAMPLE_RATE * (4.8 - relative_pitch)), int((len(sample) - 1) / ratio) + 1)
    source = np.arange(len(sample))
    positions = np.arange(frames) * ratio
    stereo = np.column_stack([np.interp(positions, source, channel) for channel in sample.T])
    attack = min(frames, SAMPLE_RATE // 1000)
    release = min(frames, round(.15 * SAMPLE_RATE))
    stereo[:attack] *= np.linspace(0., 1., attack)[:, None]
    stereo[-release:] *= np.linspace(1., 0., release)[:, None]
    stereo *= .285 * 32767 / np.max(np.abs(stereo))
    return np.rint(stereo).astype(np.int16)


def synthesize_note(midi, *, timbre=DEFAULT_TIMBRE):
    """Return a stereo note at the piano's playback sample rate."""
    if timbre == "acoustic-grand":
        return _acoustic_grand_note(midi)
    if timbre == "electric-piano":
        return _electric_piano_note(midi)
    raise ValueError(f"Unknown piano timbre: {timbre}")


def _electric_piano_note(midi):
    """Generate a stereo PCM note with a detuned tine and a short hammer transient."""
    frequency = 440 * 2 ** ((midi - 69) / 12)
    relative_pitch = (midi - MIDI_FIRST) / (MIDI_LAST - MIDI_FIRST)
    decay_scale = 1.12 - 0.46 * relative_pitch
    t = np.arange(round(SAMPLE_RATE * (4.8 - relative_pitch)), dtype=np.float64) / SAMPLE_RATE
    signal = np.zeros_like(t)
    for partial, amplitude, decay in (
        (1, 0.92, 1.73), (2, 0.29, 0.64), (3, 0.20, 0.30), (4, 0.10, 0.21),
        (5, 0.060, 0.14), (6, 0.037, 0.10), (8, 0.018, 0.085),
    ):
        f = frequency * partial * np.sqrt(1 + 0.00021 * (partial * partial - 1))
        phase = 2 * np.pi * f * t
        signal += amplitude * np.exp(-t / (decay * decay_scale)) * (
            0.72 * np.sin(phase) + 0.28 * np.sin(1.0014 * phase + 0.32))
    signal += 0.23 * np.sin(2 * np.pi * frequency * 3.53 * t) * np.exp(-t / 0.095)
    noise = np.random.default_rng(midi).standard_normal(len(t))
    signal += 0.016 * noise * np.exp(-t / 0.019)
    signal *= (1 - np.exp(-t / 0.0028)) * np.clip((t[-1] - t) / 0.20, 0, 1)
    pan = 0.34 + 0.32 * relative_pitch
    left = (1 - 0.38 * pan) * signal
    right = (0.62 + 0.38 * pan) * signal
    left[1829:] += 0.085 * signal[:-1829]
    right[1291:] += 0.095 * signal[:-1291]
    stereo = np.column_stack((left, right))
    stereo *= 0.285 / np.max(np.abs(stereo))
    return np.rint(stereo * 32767).astype(np.int16)


class PianoAudio:
    def __init__(self, *, timbre=DEFAULT_TIMBRE):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        from pygame import mixer

        self.mixer = mixer
        self.owns_mixer = mixer.get_init() is None
        if self.owns_mixer:
            mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512, allowedchanges=0)
        if mixer.get_init() != (SAMPLE_RATE, -16, 2):
            raise RuntimeError(f"{MODEL_NAME} requires 48 kHz stereo, signed 16-bit audio")
        notes = range(MIDI_FIRST, MIDI_LAST + 1)
        self.sounds = {midi: mixer.Sound(buffer=synthesize_note(midi, timbre=timbre).tobytes()) for midi in notes}
        first_channel = mixer.get_num_channels()
        mixer.set_num_channels(first_channel + len(self.sounds))
        self.channels = {midi: mixer.Channel(first_channel + i) for i, midi in enumerate(notes)}
        self.sustain = False
        self.held = set()
        self.sustained = set()

    def note_on(self, midi, velocity):
        self.held.add(midi)
        self.sustained.discard(midi)
        channel = self.channels[midi]
        channel.play(self.sounds[midi])
        channel.set_volume(0.72 * (0.24 + 0.76 * velocity ** 0.85))

    def note_off(self, midi):
        self.held.discard(midi)
        if self.sustain:
            self.sustained.add(midi)
        else:
            self.channels[midi].fadeout(125)

    def set_sustain(self, enabled):
        self.sustain = enabled
        if not enabled:
            for midi in self.sustained - self.held:
                self.channels[midi].fadeout(150)
            self.sustained.clear()

    def silence(self):
        for channel in self.channels.values():
            channel.stop()
        self.held.clear()
        self.sustained.clear()
        self.sustain = False

    def close(self):
        self.silence()
        if self.owns_mixer:
            self.mixer.quit()
