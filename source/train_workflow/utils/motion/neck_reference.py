"""Load neck motion only for its synchronized Deep Blue Town body reference."""
from hashlib import sha256
from pathlib import Path

import numpy as np


NECK_JOINTS = ("neck_pitch_joint", "neck_yaw_joint")
_TRACK_DIR = Path(__file__).resolve().parents[4] / "assets/g1_plus_o6"
_DEEP_BLUE_TRACKS = {
    2700: ("38dcbcb590bdfa2df21a565c9f73aa55006e21f6e9680efa8e7e04cbba842bba",
           "deepbluetown_neck_0_90.npz"),
    5914: ("cd4c8a1e11b22aca379bf3e5701d8734f9a32160caf4a215435dc404c22303a3",
           "deepbluetown_neck_full.npz"),
}


def verified_neck_reference(h5_path, fps, count, *, full_song=False):
    """Return the companion track only for its exact synchronized body reference."""
    entry = _DEEP_BLUE_TRACKS.get(count)
    if fps != 30 or entry is None or (count == 5914 and not full_song):
        return None
    body_hash, filename = entry
    with open(h5_path, "rb") as stream:
        if sha256(stream.read()).hexdigest() != body_hash:
            return None
    path = _TRACK_DIR / filename
    with np.load(path, allow_pickle=False) as track:
        angles = track["angles"]
        if (track["fps"].item() != fps or tuple(track["joint_names"]) != NECK_JOINTS
                or angles.shape != (count, len(NECK_JOINTS)) or not np.isfinite(angles).all()
                or ("body_sha256" in track and track["body_sha256"].item() != body_hash)):
            raise ValueError(f"Invalid G1+ neck reference: {path}")
        return angles
