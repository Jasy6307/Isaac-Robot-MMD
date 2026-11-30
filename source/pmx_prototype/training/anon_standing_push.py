"""Spatial standing disturbances and loaded corrective-step rewards."""

import math

import torch

from anon_push_waveforms import PROFILES, horizontal_axes


def standing_profiles(hz):
    return {**PROFILES, 'hold_025': (1,)*round(.25*hz), 'hold_055': (1,)*round(.55*hz)}


class StandingPushMix:
    def __init__(self, env, mass, link, settings):
        self.env, self.mass, self.link = env, mass, link
        self.hz = env.cfg['physics_hz']
        self.vertical_max = float(settings.get('vertical_max_m_s', 0.))
        self.diagonal = float(settings.get('diagonal_fraction', 0.))
        self.vertical = float(settings.get('vertical_fraction', 0.))
        if min(self.diagonal, self.vertical) < 0. or self.diagonal+self.vertical > 1.:
            raise ValueError('Invalid spatial push fractions')
        if (self.diagonal or self.vertical) and not 0. < self.vertical_max <= .55:
            raise ValueError('Invalid vertical impulse limit')
        waveforms = standing_profiles(self.hz)
        mix = settings.get('waveforms', {'impulse': 1.})
        self.names = tuple(mix)
        if not mix or any(name not in waveforms or not 0. < weight < math.inf for name, weight in mix.items()):
            raise ValueError('Invalid standing force profiles')
        width = max(len(waveforms[name]) for name in mix) + 1
        self.envelopes = torch.tensor([[*(value/sum(waveforms[name]) for value in waveforms[name]),
                                        *([0.]*(width-len(waveforms[name])))] for name in mix], device=env.device)
        self.cdf = torch.tensor(list(mix.values()), device=env.device).cumsum(0) / sum(mix.values())
        self.azimuth_cdf = None
        if weights := settings.get('azimuth_weights'):
            if len(weights) != 8 or any(not 0. < weight < math.inf for weight in weights):
                raise ValueError('Provide a finite positive weight for every azimuth sector')
            self.azimuth_cdf = torch.tensor(weights,device=env.device).cumsum(0)/sum(weights)
        self.force = torch.zeros((env.num_envs, env.robot.max_links, 3), device=env.device)
        self.wrench = torch.zeros_like(self.force[:, 0])
        self.profile = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.tick = torch.full_like(self.profile, width-1)
        self.counts = torch.zeros(8, device=env.device)
        self.elevations = torch.zeros(5, device=env.device)
        self.waveforms = torch.zeros(len(self.names), device=env.device)

    def reset(self, ids):
        self.tick[ids] = self.envelopes.shape[1]-1

    def begin(self, ids, impulse, angle, sample):
        env = self.env
        if self.azimuth_cdf is not None:
            sector = torch.searchsorted(self.azimuth_cdf,sample(ids)).clamp_max(7)
            angle = (sector*math.pi/4+sample(ids,(-math.pi/8,math.pi/8))).remainder(2*math.pi)
        forward, left = horizontal_axes(env.root[ids, 3:])
        direction = angle[:,None].cos()*forward + angle[:,None].sin()*left
        mode = sample(ids)
        vertical = mode < self.vertical
        angled = (~vertical) & (mode < self.vertical+self.diagonal)
        elevation = torch.where(angled, sample(ids, (0., math.pi/2)), 0.)
        elevation = torch.where(vertical, math.pi/2, elevation)
        up = sample(ids) < .5
        sine = elevation.sin()
        clipped = torch.minimum(impulse, self.vertical_max / sine.clamp_min(.0001))
        magnitude = torch.where(angled, clipped, impulse)
        if self.vertical:
            magnitude = torch.where(vertical, sample(ids, (.05, self.vertical_max)), magnitude)
        xy = direction * torch.where(vertical, 0., elevation.cos())[:,None]
        z = torch.where(up, sine, -sine)
        vector = torch.cat((xy, z[:,None]), dim=1)
        self.wrench[ids] = (self.mass[ids]*self.hz*magnitude)[:,None]*vector
        waveform = torch.searchsorted(self.cdf, sample(ids)).clamp_max(len(self.names)-1)
        self.profile[ids] = waveform
        self.tick[ids] = 0
        azimuth_bin = ((angle+math.pi/8)/(math.pi/4)).long() % 8
        self.counts.index_add_(0, azimuth_bin, (~vertical).float())
        elevation_bin = torch.where(vertical, torch.where(up,3,4), torch.where(angled,torch.where(up,1,2),0))
        self.elevations.index_add_(0,elevation_bin,torch.ones_like(z))
        self.waveforms.index_add_(0,waveform,torch.ones_like(z))
        return magnitude

    def apply(self):
        weight = self.envelopes[self.profile, self.tick]
        self.force[:, self.link] = self.wrench * weight[:,None]
        self.env.robot.apply_forces_and_torques_at_position(self.force, None, None, self.env.ids, True)
        self.tick.add_(1).clamp_max_(self.envelopes.shape[1]-1)

    def summary(self):
        return dict(standing_azimuth_counts=[int(value) for value in self.counts.tolist()],
                    standing_elevation_counts=dict(zip(('horizontal','oblique_up','oblique_down','up','down'),
                                                       map(int,self.elevations.tolist()))),
                    standing_force_profiles=dict(zip(self.names,map(int,self.waveforms.tolist()))))


class LoadedStandingSteps:
    def __init__(self, mass, dt):
        self.mass, self.dt = mass, dt
        self.foot = torch.full_like(mass,-1,dtype=torch.long)
        self.paid = torch.zeros_like(self.foot)
        self.last_foot = self.foot.clone()
        self.load_time = torch.zeros_like(mass)
        self.age = self.load_time.clone()
        self.speed = self.load_time.clone()

    def reset(self, ids):
        self.foot[ids] = -1
        self.last_foot[ids] = -1
        self.paid[ids] = 0
        self.load_time[ids] = 0.
        self.age[ids] = 0.

    def reward(self, active, recovery_age, landed, quality, speed, normal_force):
        valid = landed & (quality > .035) & (speed[:,None] > .15)
        valid &= (self.last_foot[:,None] != torch.arange(2,device=speed.device)[None])
        value, foot = (valid*quality).max(dim=1)
        choose = active & (recovery_age < 2.9) & (self.paid < 3) & (self.foot < 0) & (value > 0.)
        self.foot = torch.where(choose,foot,self.foot)
        self.age = torch.where(choose,0.,self.age)
        self.speed = torch.where(choose,speed,self.speed)
        pending = active & (self.foot >= 0)
        load = normal_force.gather(1,self.foot.clamp_min(0)[:,None]).squeeze(1) / (9.81*self.mass)
        bearing = pending & (load >= .17)
        self.load_time = torch.where(bearing,self.load_time+self.dt,0.)
        self.age = torch.where(pending,self.age+self.dt,0.)
        brake = ((self.speed-speed)/.20).clamp(0.,1.)
        caught = (self.load_time >= .065) & (brake >= .25)
        early = (1.-recovery_age/3.).clamp(.45,1.)
        reward = caught * early * (.45 + .55*brake)
        self.paid += caught
        self.last_foot = torch.where(caught,self.foot,self.last_foot)
        self.foot = torch.where(pending & ~caught & (self.age <= .42),self.foot,-1)
        self.load_time = torch.where(self.foot >= 0,self.load_time,0.)
        return reward, caught, bearing*brake*self.dt
