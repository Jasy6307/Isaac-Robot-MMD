"""MimicNow-R1: independent CPU MuJoCo environments. No training side effects."""
import os
import sys
from pathlib import Path
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np
import torch
import mujoco as mj
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "output/mimicnow_iris_20261228"
OUTPUT = ROOT / "output/mimicnow_r1"
BASE_SHA = "1afd6a425b64dde70aefd10e97fbd6a4d56d82ae0b8a2361b70eb964608b4069"
H5_SHA = "0461b993831f936b8f82e5a509f8a67291e499ef0181e1af596e41570f26651d"
GAP_SHA = "84d78c5c14b053a59f7680de97bd5c6fe6f0e476216e9f218cd659ec96287a9e"
spec = importlib.util.spec_from_file_location("iris_adapter", LAB / "verify.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
from mimicnow.rotations import yaw_mat

CHECKPOINT = adapter.O / "checkpoints/mimicnow_seed0.pt"
T = adapter.T
DT = 0.02
LIMIT = 0.08  # radians per PD target, not normalized policy actions


def verify_inputs():
    for path, digest in [(CHECKPOINT, BASE_SHA), (adapter.H5, H5_SHA),
                         (adapter.O / "data/g1_description/leg_gap_net.pt", GAP_SHA)]:
        if adapter.sha256(path) != digest:
            raise ValueError(f"Unexpected input: {path}")


def frozen_policy():
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    arch, cfg = ck["architecture"], ck["args"]
    k, h = cfg["goal_frames"], cfg["hist"]
    pi = adapter.Policy(adapter.OBS_DIM, 73*k, hist=h, hidden=tuple(arch["policy_hidden"]),
                        encoder_hidden=arch.get("encoder_hidden"),
                        action_prior=arch.get("action_prior", "off"),
                        action_prior_rho=arch.get("action_prior_rho", 0.))
    pi.load_state_dict(ck["pi"], strict=True)
    return pi.eval().requires_grad_(False), k, h, cfg.get("start_gap", .01)


class ParallelIris:
    """Each lane owns an MjData. MuJoCo steps release the GIL. Only the model is shared."""
    def __init__(self, count=4, workers=2, random_starts=False, seed=42):
        if not 1 <= workers <= count:
            raise ValueError("Require 1 <= workers <= environments")
        verify_inputs()
        self.n, self.random_starts = count, random_starts
        self.rng = torch.Generator().manual_seed(seed)
        with TemporaryDirectory(prefix="r1_iris_") as tmp:
            self.motion, self.reference30 = adapter.prepare(Path(tmp))
        self.last = len(self.motion.states)-1
        self.pi, self.k, self.h, gap = frozen_policy()
        kin = adapter.G1Kinematics("cpu")
        self.default = T(adapter.bot.default_joint_pos_list())
        self.scale = T([adapter.bot.action_scale(j) for j in adapter.names])
        self.mdp = adapter.MDP(kin, self.motion, self.default)
        self.motion.kin = kin
        self.separator = adapter.LegSeparator(kin, "cpu", gap) if gap else None
        self.model = adapter.model()
        self.data = [mj.MjData(self.model) for _ in range(count)]
        self.feet = [self.model.body(side+"_ankle_roll_link").id for side in ("left","right")]
        self.f = torch.zeros(count, dtype=torch.long)
        self.history = torch.zeros(count, self.h, adapter.OBS_DIM)
        self.prev = torch.zeros(count, 29)
        self.delta = torch.zeros_like(self.prev)
        self.contact = torch.zeros(count, 4)
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="r1")
        self.reset(torch.arange(count))

    def close(self):
        self.pool.shutdown(wait=True)

    @torch.no_grad()
    def reset(self, ids, starts=None):
        ids = torch.as_tensor(ids, dtype=torch.long)
        if not len(ids):
            return
        if starts is None:
            starts = torch.zeros_like(ids)
            if self.random_starts:
                starts = torch.randint(0, 775, ids.shape, generator=self.rng)
                starts[torch.rand(ids.shape, generator=self.rng) < .25] = 0
        starts = torch.as_tensor(starts, dtype=torch.long)
        if starts.shape != ids.shape or (starts < 0).any() or (starts >= self.last).any():
            raise ValueError("Invalid start frames")
        self.f[ids] = starts
        p, R, v, w, q, qd = self.motion.ref_state(starts)
        q = q.clamp(self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        if self.separator:
            q, _ = self.separator(q)
        for j, i in enumerate(ids.tolist()):
            d = self.data[i]
            mj.mj_resetData(self.model, d)
            quat = Rotation.from_matrix(R[j].numpy()).as_quat()[[3,0,1,2]]
            d.qpos[:] = np.r_[p[j], quat, q[j]]
            d.qvel[:] = np.r_[v[j], R[j].T @ w[j], qd[j]]
            d.ctrl[:] = q[j].numpy()
        self.prev[ids] = self.delta[ids] = 0
        self.contact[ids] = 0  # no measured force before first step
        self._observe(ids, fresh=True)

    def state(self, ids):
        x = np.stack([self.data[i].qpos for i in ids.tolist()])
        v = np.stack([self.data[i].qvel for i in ids.tolist()])
        R = Rotation.from_quat(x[:,[4,5,6,3]]).as_matrix()
        return tuple(map(T, (x[:,:3], R, v[:,:3], (R @ v[:,3:6,None]).squeeze(-1),
                             x[:,7:], v[:,6:])))

    def feedback(self, state, f):
        p, R, v = state[:3]
        ref = self.motion
        local = yaw_mat(R).transpose(1,2)
        xy = (local @ (ref.root_p[f]-p).unsqueeze(-1))[:,:2,0]
        vel = (local @ (ref.root_v[f]-v).unsqueeze(-1))[:,:2,0]
        heading = (local @ yaw_mat(ref.root_R[f]))[:,:2,0]
        return torch.cat([xy, vel, heading], dim=1)

    @torch.no_grad()
    def _observe(self, ids, fresh):
        s, f = self.state(ids), self.f[ids]
        o = self.mdp.obs(s, self.prev[ids], torch.zeros(len(ids),33), f)
        hist = o[:,None].expand(-1,self.h,-1) if fresh else torch.cat(
            (self.history[ids,1:], o[:,None]), 1)
        self.history[ids] = hist
        base = self.pi(hist, self.motion.goal(f,self.k))
        features = torch.cat([self.feedback(s,f), self.contact[ids], base, self.delta[ids]/LIMIT,
                              self.pi.obs_norm(o).clamp(-6,6)], 1)
        if not torch.isfinite(features).all():
            raise FloatingPointError("Nonfinite observations")
        if not hasattr(self, "obs"):
            self.obs = torch.empty(self.n,features.size(1))
            self.base = torch.empty_like(self.prev)
        self.obs[ids], self.base[ids] = features, base

    def _advance(self, d):
        mj.mj_step(self.model, d, nstep=4)
        # Last substep: normal force and tangential point velocity on the static floor.
        force, weighted = np.zeros(2), np.zeros(2)
        wrench = np.empty(6)
        jac = np.empty((3,self.model.nv))
        for j,c in enumerate(d.contact):
            b1,b2 = self.model.geom_bodyid[c.geom]
            foot = max(b1,b2)
            if min(b1,b2) != 0 or foot not in self.feet:
                continue
            k = self.feet.index(foot)
            mj.mj_contactForce(self.model,d,j,wrench)
            mj.mj_jac(self.model,d,jac,None,c.pos,foot)
            force[k] += wrench[0]
            weighted[k] += wrench[0]*np.linalg.norm(jac[:2] @ d.qvel)
        touching = force > 5.
        return np.r_[touching, np.where(touching,weighted/np.maximum(force,1e-6),0.)]

    @torch.no_grad()
    def step(self, latent):
        if latent.shape != (self.n,29) or not torch.isfinite(latent).all():
            raise ValueError("Expected finite [envs,29] residual logits")
        delta = LIMIT*latent.tanh()
        applied = self.base + delta/self.scale
        ctrl = self.default + self.scale*applied
        for d, target in zip(self.data,ctrl.numpy()):
            d.ctrl[:] = target
        self.contact = T(np.stack(list(self.pool.map(self._advance,self.data))))
        self.f += 1
        ids = torch.arange(self.n)
        s = self.state(ids)
        feedback = self.feedback(s,self.f)
        xy = feedback[:,:2].norm(dim=1)
        speed = feedback[:,2:4].norm(dim=1)
        height = (s[0][:,2]-self.motion.root_p[self.f,2]).abs()
        up = (s[1][:,:,2]*self.motion.root_R[self.f,:,2]).sum(1).clamp(-1,1)
        joint = (s[4]-self.motion.q[self.f]).square().mean(1)
        slip = self.contact[:,2:].sum(1)
        failed = self.mdp.termination(s,self.f)
        done = failed | (self.f == self.last)
        reward = (2*torch.exp(-xy/.20) - .5*xy + torch.exp(-speed/.5)
                  + torch.exp(-joint/.08) + .5*torch.exp(-height/.08)
                  + .5*up + .25*feedback[:,4] - .3*slip
                  - .1*(delta/LIMIT).square().mean(1)
                  - .1*((delta-self.delta)/LIMIT).square().mean(1) - 5*failed.float())
        if not torch.isfinite(reward).all():
            raise FloatingPointError("Nonfinite rewards")
        info = dict(xy_m=xy, speed_mps=speed, slip_mps=slip, failed=failed,
                    frame=self.f.clone(), delta_rad=delta.clone(), target=ctrl)
        if done.any():
            info["final_qpos"] = {i: self.data[i].qpos.copy() for i in ids[done].tolist()}
        self.prev, self.delta = applied, delta
        # Compute the next observation before resetting only completed lanes.
        live = ids[~done]
        if len(live):
            self._observe(live, fresh=False)
        self.reset(ids[done])
        return self.obs.clone(), reward, done, info

