"""Read-only IRIS OUT and seed 0 adapter. No simulator initialization."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "output/mimicnow_iris_20261228"
OUTPUT = ROOT / "output/mimicnow_r1"
BASE_SHA = "1afd6a425b64dde70aefd10e97fbd6a4d56d82ae0b8a2361b70eb964608b4069"
H5_SHA = "0461b993831f936b8f82e5a509f8a67291e499ef0181e1af596e41570f26651d"
O = LAB / "official"
CHECKPOINT = O / "checkpoints/mimicnow_seed0.pt"
H5 = ROOT / "media/dance/IRIS_OUT/IRIS_OUT_gesture_final_v2.h5"
LIMIT = 0.08


def verify_inputs():
    for path, expected in ((H5, H5_SHA), (CHECKPOINT, BASE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected input: {path}")


def load_base(device):
    import torch
    import h5py
    import numpy as np
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(O))
    from mimicnow import robot as bot
    from mimicnow.networks import Policy
    from mimicnow.motion import MotionLib
    from mimicnow.mdp import MDP, OBS_DIM
    from tools.prepare_bones_seed import resample_state

    names = list(bot.G1_JOINT_NAMES)
    def T(x):
        return torch.as_tensor(x, dtype=torch.float32)

    with h5py.File(H5) as h:
        cols = list(h['joint_names'].asstr()[:])
        idx = [cols.index(n) for n in names]
        q = (h['joint_pos_delta'][:] + h.attrs['record_baseline_joint_pos'])[:,idx]
        p = h['root_pos_delta'][:] + h.attrs['record_root_anchor_pos']
        rot = Rotation.from_quat(h['root_quat_delta_wxyz'][:, :][:,[1,2,3,0]]) * Rotation.from_quat(h.attrs['record_root_anchor_quat_wxyz'][[1,2,3,0]])
        fps = float(h.attrs['fps'])
        assert fps == 30 and len(p)==465 and h['root_valid'][:].all()
    raw = np.c_[p,rot.as_quat(),q]
    # Hold through the last frame interval and two extra seconds.
    ext = np.vstack([raw, np.repeat(raw[-1:],61,axis=0)])
    states = resample_state(T(ext[:,:3]), T(ext[:,[6,3,4,5]]), T(ext[:,7:]),fps)
    assert states.shape==(876,76) and np.isfinite(states).all()
    m = MotionLib.__new__(MotionLib)
    m.states = T(states).to(device)
    m.root_p,m.root_R,m.root_v,m.root_w,m.q,m.qd = m.states.split([3,9,3,3,29,29],1)
    m.root_R = m.root_R.reshape(-1,3,3)
    m.clip_id = torch.zeros(len(states),dtype=torch.long, device=device)
    m.clip_end = torch.tensor([len(states)-1], device=device)

    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    arch, cfg = ck["architecture"], ck["args"]
    k, h = cfg["goal_frames"], cfg["hist"]
    pi = Policy(OBS_DIM, 73*k, hist=h, hidden=tuple(arch["policy_hidden"]),
                        encoder_hidden=arch.get("encoder_hidden"),
                        action_prior=arch.get("action_prior", "off"),
                        action_prior_rho=arch.get("action_prior_rho", 0.))
    pi.load_state_dict(ck["pi"], strict=True)
    pi = pi.eval().requires_grad_(False).to(device)
    # Only MDP.obs is used. No MuJoCo kinematics or simulator is constructed.
    observer = MDP.__new__(MDP)
    observer.default_q = T(bot.default_joint_pos_list()).to(device)
    observer.motion = m
    scale = T([bot.action_scale(j) for j in names]).to(device)
    return pi, observer, names, scale, k, h, OBS_DIM

