"""Small local model-based learner for the double-support curriculum."""
import torch
from torch import nn
from torch.nn import functional as F


def fit_linear(layer,x,y,ridge):
    x = torch.cat([x,torch.ones_like(x[:,:1])],1).double()
    reg = torch.eye(x.shape[1],device=x.device,dtype=x.dtype)*ridge
    solution = torch.linalg.solve(x.T@x+reg,x.T@y.double())
    layer.weight.copy_(solution[:-1].T)
    layer.bias.copy_(solution[-1])


class World(nn.Module):
    """Fit a linear local transition plus a nonlinear residual over five real steps."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(106))
        self.register_buffer("std",torch.ones(106))
        self.register_buffer("units",torch.ones(75))
        self.linear = nn.Linear(106,75)
        self.linear.requires_grad_(False)
        self.net = nn.Sequential(nn.Linear(106,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,75))

    @staticmethod
    def inputs(s,a):
        return torch.cat((s,a-s[:,13:44]),1)

    @staticmethod
    def base(s):
        return torch.cat((s[:,:7],s[:,7:13]*0,s[:,13:44],s[:,44:]*0),1)

    @torch.no_grad()
    def calibrate(self,data):
        s,a,n = [torch.cat([d[k].flatten(0,1) for d in data]) for k in ("s","target","s1")]
        x,y = self.inputs(s,a), n-self.base(s)
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp_min(.002))
        self.units.copy_(y.std(0).clamp_min(.0002))
        fit_linear(self.linear,(x-self.mean)/self.std,y/self.units,1.)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,s,target):
        x = (self.inputs(s,target)-self.mean)/self.std
        out = self.base(s)+self.units*(self.linear(x)+self.net(x.clamp(-6,6)))
        return torch.cat([out[:,:3],F.normalize(out[:,3:7],dim=-1),out[:,7:]],1)


class Actor(nn.Module):
    """Learned reference projection and neural feedback. No teacher call in forward."""
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(66,31)
        self.projection.requires_grad_(False)
        self.feedback = nn.Sequential(nn.Linear(75+62,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,31),nn.Tanh())
        nn.init.zeros_(self.feedback[-2].weight)
        nn.init.zeros_(self.feedback[-2].bias)
        self.register_buffer("radius",torch.full((31,),.025))
        self.radius[[9,10,22,23]] = .002
        self.radius[11:18] = self.radius[24:] = .06

    @staticmethod
    def features(s,r):
        return torch.cat([r[:,18:],torch.sin(r[:,[29,42]]),s[:,[0,7]]*10],1)

    @torch.no_grad()
    def initialize(self,data):
        x = torch.cat([self.features(d["s"].flatten(0,1),d["ref"].flatten(0,1)) for d in data])
        y = torch.cat([d["expert"].flatten(0,1) for d in data])
        fit_linear(self.projection,x,y,1e-5)

    def forward(self,s,r):
        base = self.projection(self.features(s,r))
        h = torch.cat([s[:,:13],s[:,13:44]-r[:,18:49],s[:,44:]*.1,r[:,18:49],r[:,49:]*.1],1)
        return base+self.radius*self.feedback(h)


def critic():
    return nn.Sequential(nn.Linear(75+62,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))


def sample(data,steps,batch):
    # Each entry is one intact clip, rows never cross a reset.
    d = data[torch.randint(len(data),()).item()]
    length,count = d["s"].shape[:2]
    dev = d["s"].device
    row = torch.randint(count,(batch,),device=dev)
    f = torch.randint(length-steps+1,(batch,),device=dev)[None]+torch.arange(steps,device=dev)[:,None]
    return {k:v[f,row] for k,v in d.items()}


def train_world(wm,data,iterations,window):
    wm.calibrate(data)
    wm.net.requires_grad_(True)
    opt = torch.optim.Adam(wm.net.parameters(),lr=.001)
    for _ in range(iterations):
        d = sample(data,window,256)
        s = d["s"][0]
        loss = 0.
        for a,y in zip(d["target"],d["s1"]):
            s = wm(s,a)
            loss = loss+F.smooth_l1_loss(s/wm.units,y/wm.units)/window
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    wm.requires_grad_(False)
    return loss.item()


@torch.no_grad()
def prediction(wm,d):
    out = {}
    length = len(d["s"])-19
    s = start = d["s"][:length,0]
    for i in range(20):
        s = wm(s,d["target"][i:i+length,0])
        if i+1 in (1,5,20):
            y = d["s1"][i:i+length,0]
            cv = start[:,13:44]+start[:,44:]*(i+1)/30
            out[i+1] = dict(q_deg=(s[:,13:44]-y[:,13:44]).abs().mean().rad2deg().item(),
                            cv_deg=(cv-y[:,13:44]).abs().mean().rad2deg().item(),
                            root_m=(s[:,:3]-y[:,:3]).norm(dim=-1).mean().item(),
                            velocity_mae=(s[:,44:]-y[:,44:]).abs().mean().item())
    return out


def improve(actor,value,wm,data,limits,cfg,iterations):
    policy_opt = torch.optim.Adam(actor.feedback.parameters(),lr=.0007)
    critic_opt = torch.optim.Adam(value.parameters(),lr=.002)
    gamma,lam = cfg["gamma"],cfg["lam"]
    def evaluate(s,r):
        return value(torch.cat([s,r[...,18:]],-1)).squeeze(-1)
    for _ in range(iterations):
        d = sample(data,cfg["horizon"],128)
        s = d["s"][0]
        costs,states = [],[]
        value.requires_grad_(False)
        for r in d["ref"]:
            a = actor(s,r).clamp(limits[:,0],limits[:,1])
            states.append(s)
            s = wm(s,a)
            cost = (s[:,13:44]-r[:,18:49]).square().sum(1)
            cost = cost+.002*(s[:,44:]-r[:,49:]).square().sum(1)
            cost = cost+10*(s[:,:3]-r[:,:3]).square().sum(1)+2*s[:,4:7].square().sum(1)
            cost = cost+.15*(a-actor.projection(actor.features(states[-1],r))).square().sum(1)
            costs.append(cost/30)
        # Minimize lambda-return of tracking costs, with critic bootstrap.
        v = evaluate(torch.stack(states+[s]),torch.cat([d["ref"],d["ref"][-1:]]))
        ret = v[-1]
        targets = []
        for i in reversed(range(len(costs))):
            ret = costs[i]+gamma*((1-lam)*v[i+1]+lam*ret)
            targets.append(ret.detach())
        policy_opt.zero_grad()
        ret.mean().backward()
        nn.utils.clip_grad_norm_(actor.feedback.parameters(),.5,error_if_nonfinite=True)
        policy_opt.step()
        value.requires_grad_(True)
        loss = F.mse_loss(evaluate(torch.stack(states).detach(),d["ref"]),torch.stack(targets[::-1]))
        critic_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(value.parameters(),1.,error_if_nonfinite=True)
        critic_opt.step()
    return dict(actor_cost=ret.mean().item(),value_loss=loss.item())
