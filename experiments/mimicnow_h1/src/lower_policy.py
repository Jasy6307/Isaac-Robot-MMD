"""Reference-conditioned extension of the frozen L2 projection."""
import torch
from torch import nn
from .c_models import Actor, fit_linear


class ExtendedActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.upper = Actor().requires_grad_(False)
        self.projection = nn.Linear(27,31).requires_grad_(False)
        self.feedback = nn.Sequential(nn.Linear(137,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),
                                      nn.Linear(64,31),nn.Tanh())
        nn.init.zeros_(self.feedback[-2].weight)
        nn.init.zeros_(self.feedback[-2].bias)
        self.register_buffer("radius",torch.full((31,),.005))
        self.radius[[6,7,8,9,10,19,20,21,22,23]] = .0015

    @staticmethod
    def features(s,r):
        q = r[:,18:49]+.048*r[:,49:]
        x = (2.5*(s[:,0]-r[:,0]+.24*(s[:,7]-r[:,12]))).clamp(-.14,.14)
        y = s[:,1]-r[:,1]+.28*s[:,8]
        roll = (s[:,1]+.05*s[:,8])/.794
        pitch = (s[:,0]+.05*s[:,7])/.794
        roll_joint = roll+2*s[:,4]+.06*s[:,10]
        pitch_joint = pitch-2*s[:,5]-.06*s[:,11]
        fields = [x,y,r[:,1]]
        for j in (6,19):
            sw = ((r[:,18+j+2]-r[:,18+27-j])*6).clamp(0,1)
            fields.extend([q[:,j+1],q[:,j+2],q[:,j+3],r[:,18+j+2],sw,
                           sw*y,sw*r[:,1],sw*roll_joint,sw*pitch_joint,sw*roll,sw*(x+pitch),
                           sw*(q[:,j+3]+.48*q[:,j+2])])
        return torch.stack(fields,-1)

    @torch.no_grad()
    def initialize(self,data):
        features,targets = [],[]
        for d in data:
            features.append(self.features(d["s"].flatten(0,1),d["ref"].flatten(0,1)))
            targets.append(d["expert"].flatten(0,1))
        fit_linear(self.projection,torch.cat(features),torch.cat(targets),1e-7)

    def forward(self,s,r):
        # Activity is inferred from leg reference, with no clip id or clock.
        activity = (r[:,[24,26,39,55,57,70]].abs().sum(1,keepdim=True)*50).clamp(0,1)
        prior = self.upper(s,r)
        x = torch.cat([s[:,:13],s[:,13:44]-r[:,18:49],s[:,44:]*.1,r[:,18:49],r[:,49:]*.1],1)
        trained = self.projection(self.features(s,r))+self.radius*self.feedback(x)
        return torch.lerp(prior,trained,activity)
