"""Detect a persistent horizontal load using simulated foot force and body momentum."""

import copy
import hashlib
from pathlib import Path

import torch


class ExternalForceObserver:
    """Estimate applied horizontal force on flat ground during upright locomotion."""

    def __init__(self, env):
        self.env = env
        self.task = env.unwrapped.task
        self.previous_hook = self.task._record_substep
        self.had_hook = '_record_substep' in vars(self.task)
        self.contact = env.view.create_rigid_contact_view('/World/envs/env_*/Robot/Bodies/*_ankle_roll',
            ['/World/Ground'], max_contact_data_count=max(env.num_envs*64, 64))
        indices = {str(path): i for i, path in enumerate(self.contact.sensor_paths)}
        self.sensors = torch.tensor([[indices[f'{path}/Bodies/{side}_ankle_roll'] for side in ('left', 'right')]
                                    for path in env.robot.prim_paths], device=env.device)
        self.mass = env.robot.get_masses().to(env.device)[:, :, None]
        self.before = self.momentum()
        self.ground = torch.zeros_like(self.before)
        self.task._record_substep = self.record_contact

    def momentum(self):
        return (self.env.robot.get_link_velocities()[..., :2] * self.mass).sum(dim=1)

    def record_contact(self):
        self.previous_hook()
        tangent, _, counts, starts = self.contact.get_friction_data(1.)
        lower = starts[self.sensors, 0].long().clamp(min=0)
        upper = lower + counts[self.sensors, 0].long()
        prefix = torch.nn.functional.pad(tangent[:, :2].cumsum(dim=0), (0, 0, 1, 0))
        normal = self.contact.get_contact_force_matrix(1.)[self.sensors, 0, :2].sum(dim=1)
        self.ground += (prefix[upper] - prefix[lower]).sum(dim=1) + normal

    def reset(self):
        self.before = self.momentum()
        self.ground.zero_()

    def estimate(self):
        current = self.momentum()
        applied = (current - self.before - self.ground) / self.env.dt
        self.before = current
        self.ground.zero_()
        return applied

    def close(self):
        if self.had_hook:
            self.task._record_substep = self.previous_hook
        else:
            del self.task._record_substep


class StandingLoadPolicy:
    """Keep the reference controller until the sensors confirm a sustained load."""

    def __init__(self, env, reference, adaptive, *, recorded_force=False):
        self.env = env
        self.reference = reference
        self.adaptive = adaptive
        self.observer = None if recorded_force else ExternalForceObserver(env)
        self.confirm_frames = max(3, round(.20/env.dt))
        self.linger_frames = round(2.8/env.dt)
        self.previous = torch.zeros((env.num_envs, 2), device=env.device)
        self.consistent = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.linger = torch.zeros_like(self.consistent)
        self.blend = torch.zeros(env.num_envs, device=env.device)

    def reset(self):
        if self.observer is not None:
            self.observer.reset()
        self.previous.zero_()
        self.consistent.zero_()
        self.linger.zero_()
        self.blend.zero_()

    def __call__(self, observation, *, reference_action=None, force_feedback=None):
        if reference_action is None:
            reference_action = self.reference(observation)
        if self.observer is None:
            if force_feedback is None:
                raise ValueError('This standing controller needs the force applied during the previous step')
            applied = force_feedback.nan_to_num()
        else:
            applied = self.observer.estimate().nan_to_num()
        raw = observation['policy']
        standing = raw[:, 9:12].abs().amax(dim=-1) < .015
        upright = (self.env.poses[:, self.env.pelvis_id, 2] > .68) & (raw[:, 8] < -.60)
        eligible = standing & upright
        force = applied.norm(dim=-1)
        valid = eligible & (force >= 20.) & (force <= 800.)
        compatible = (applied - self.previous).norm(dim=-1) <= 8. + .18*self.previous.norm(dim=-1)
        self.consistent = torch.where(valid, torch.where(compatible, self.consistent+1, 1), 0)
        self.previous = applied
        sustained = self.consistent >= self.confirm_frames
        self.linger = torch.where(sustained, self.linger_frames, (self.linger-1).clamp_min(0))
        self.linger.masked_fill_(~eligible, 0)
        delta = torch.where(self.linger>0, self.env.dt/.10, -self.env.dt/.20)
        self.blend = (self.blend+delta).clamp(0.,1.) * eligible
        if not bool(self.blend.any()):
            return reference_action
        tuned = self.adaptive(observation)
        return torch.where(self.blend[:, None]>0., torch.lerp(reference_action,tuned,self.blend[:, None]), reference_action)

    def close(self):
        if self.observer is not None:
            self.observer.close()


def reference_actor(adaptive, state, device):
    frozen = copy.deepcopy(adaptive).to(device).eval().requires_grad_(False)
    frozen.load_state_dict(state['actor_state_dict'])
    return frozen


def load_reference(adaptive, settings, device):
    path = Path(settings['checkpoint'])
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != settings['sha256']:
            raise ValueError(f'The standing load reference checkpoint has changed: {path}')
        handle.seek(0)
        state = torch.load(handle, map_location=device, weights_only=True)
    return reference_actor(adaptive, state, device)
