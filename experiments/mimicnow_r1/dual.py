"""Dual-branch R1 pilot. SDK order is legs (12), waist (3), arms (14)."""
import torch
from torch import nn
from torch.distributions import Normal
from official_base import LIMIT
from residual import advantages

SPEC = dict(version="dual-v1", start_probabilities=[.3,.45,.25], tail_start=625,
            progress_gain=8., progress_clip_m=.05, noise=[.055,.04,.022], actor_lr=.0002,
            critic_lr=.0006, target_kl=.02, clip=.2)


class MixedStarts:
    """AutoJumpController calls this only outside validation."""
    def __init__(self, device):
        self.counts = torch.zeros(3,device=device,dtype=torch.long)

    def sample(self, ids, steps):
        if steps != 875:
            raise ValueError("IRIS OUT requires 875 steps")
        u = torch.rand(ids.shape, device=ids.device)
        p, q, _ = SPEC["start_probabilities"]
        group = (u >= p).long() + (u >= p+q).long()
        self.counts.scatter_add_(0, group, torch.ones_like(group))
        start = torch.where(group == 1, torch.randint(1,775,ids.shape,device=ids.device),
                            torch.where(group == 2, torch.randint(SPEC["tail_start"],775,ids.shape,device=ids.device),0))
        return start, steps-start


def progress(previous_xy, terminal_xy):
    # Distances before action and after physics, both before any reset.
    cap = SPEC["progress_clip_m"]
    return SPEC["progress_gain"] * (previous_xy-terminal_xy).clamp(-cap,cap)


class Branches(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.feedback = nn.Sequential(nn.Linear(12,64), nn.SiLU(), nn.Linear(64,48), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(157,96), nn.SiLU(), nn.Linear(96,48), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,29 if actor else 1))
        if actor:
            self.direct = nn.Linear(4,29,bias=False)
            nn.init.zeros_(self.direct.weight)
            nn.init.zeros_(self.fuse[-1].weight)
            nn.init.zeros_(self.fuse[-1].bias)
            self.register_buffer("gain",torch.tensor([1.]*12+[.7]*3+[.25]*14))
        self.register_buffer("scale", torch.tensor([2.,2.,2.,2.,1.,1.,1.,1.,1.,1.,1.,1.]))

    def forward(self, obs):
        f = (torch.cat((obs[...,:10],obs[...,167:]),-1)*self.scale).clamp(-4,4)
        b = torch.cat((obs[...,10:39]/3,obs[...,39:68]*10,obs[...,68:167]*.5),-1).clamp(-4,4)
        y = self.fuse(torch.cat((self.feedback(f),self.body(b)),-1))
        if hasattr(self,"direct"):
            return self.gain*(y+self.direct(f[...,:4]))
        return y.squeeze(-1)


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Branches(True)
        self.critic = Branches(False)
        a,b,c = SPEC["noise"]
        self.register_buffer("sigma",torch.tensor([a]*12+[b]*3+[c]*14))

    def forward(self, obs):
        return Normal(self.actor(obs),self.sigma,validate_args=False),self.critic(obs)


@torch.no_grad()
def sensitivity(net, obs):
    y = net.actor(obs).tanh()
    altered = obs.clone()
    altered[...,:2] = 0.
    diff = y - net.actor(altered).tanh()
    return torch.stack([y.square().mean(),diff.square().mean(),y.abs().max().square()]).sqrt().mul(LIMIT).rad2deg()


def train_dual(env, net, folder, config, validate, args, render):
    import json
    from official_base import verify_inputs
    sampler = MixedStarts(env.device)
    env.ctrl.full_practice = sampler
    env.reset()
    opt = torch.optim.Adam([dict(params=net.actor.parameters(),lr=SPEC["actor_lr"]),
                            dict(params=net.critic.parameters(),lr=SPEC["critic_lr"])])
    managed = {id(p) for g in opt.param_groups for p in g["params"]}
    if env.pi.training or any(p.requires_grad or id(p) in managed for p in env.pi.parameters()):
        raise RuntimeError("Official policy must stay frozen")
    for iteration in range(1,args.iterations+1):
        samples = []
        with torch.no_grad():
            for _ in range(config["horizon"]):
                obs = env.obs
                dist, v = net(obs)
                a = dist.sample()
                _, r, done, info = env.step(a)
                samples.append((obs,a,dist.mean,dist.log_prob(a).sum(-1),v,r,done,
                                info["xy_m"],info["failed"],info["progress"],info["hold"]))
            obs,a,mu,logp,v,r,done,xy,failed,bonus,hold = map(torch.stack,zip(*samples))
            gae,ret = advantages(r,v,done,net(env.obs)[1])
            sd = gae.std(unbiased=False).clamp_min(1e-8)
            adv = (gae-gae.mean())/sd
            ev = 1-gae.var(unbiased=False)/ret.var(unbiased=False).clamp_min(1e-8)
            flat = [t.flatten(0,1) for t in (obs,a,mu,logp,adv,ret)]
            amp,response,peak = sensitivity(net,flat[0][::31])
            sampled = (LIMIT*a.tanh()).square().mean().sqrt().rad2deg()
            del samples
        stats = []
        stop_actor = False
        for _ in range(config["epochs"]):
            for ix in torch.randperm(len(flat[0]),device=env.device).chunk(config["minibatches"]):
                x,act,old_mu,lp,weight,target = [t[ix] for t in flat]
                dist,val = net(x)
                kl = .5*((dist.mean.detach()-old_mu)/net.sigma).square().sum(-1).mean()
                if kl > SPEC["target_kl"]:
                    stop_actor = True
                ratio = (dist.log_prob(act).sum(-1)-lp).exp()
                clip = SPEC["clip"]
                policy = -torch.minimum(ratio*weight,ratio.clamp(1-clip,1+clip)*weight).mean()
                value = .5*(val-target).square().mean()
                opt.zero_grad(set_to_none=True)
                loss = value if stop_actor else value+policy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid PPO loss")
                loss.backward()
                ag = (torch.zeros_like(kl) if stop_actor else
                      nn.utils.clip_grad_norm_(net.actor.parameters(),1.,error_if_nonfinite=True))
                cg = nn.utils.clip_grad_norm_(net.critic.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                stats.append(torch.stack((kl,((ratio.detach()-1).abs()>clip).float().mean(),
                                          policy.detach(),value.detach(),ag,cg,kl.new_tensor(float(not stop_actor)))))
        m = torch.stack(stats)
        keys = ("kl","clip_fraction","actor_loss","critic_loss","actor_grad","critic_grad","actor_active_fraction")
        row = dict(zip(keys,m.mean(0).tolist()))
        row.update(iteration=iteration,reward=r.mean().item(),xy_m=xy.mean().item(),
                   failures=failed.sum().item(),completed=(done & ~failed).sum().item(),
                   xy_reward=-.24*xy.mean().item(),hold_reward=hold.mean().item(),
                   progress_reward=bonus.mean().item(),progress_sd=bonus.std().item(),
                   hold_fraction=obs[...,-1].mean().item(),adv_sd=sd.item(),explained_variance=ev.item(),
                   within_time_adv_fraction=adv.var(1,unbiased=False).mean().item(),
                   actor_rms_deg=amp.item(),xy_response_deg=response.item(),actor_peak_sample_deg=peak.item(),
                   sampled_rms_deg=sampled.item(),reset_counts=sampler.counts.tolist(),kl_max=m[:,0].max().item())
        sampler.counts.zero_()
        with (folder/"metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        print(iteration,"xy",row["xy_m"],"KL",row["kl"],"response",row["xy_response_deg"],flush=True)
        render(folder,args,"双分支残差训练")
        if iteration%50==0 or iteration==args.iterations:
            verify_inputs()
            torch.save(dict(residual=net.state_dict(),optimizer=opt.state_dict(),config=config,
                            iteration=iteration),folder/f"r1_{iteration:06d}.pt")
        if iteration%args.validate_every==0 or iteration==args.iterations:
            render(folder,args,"整段验收")
            validate(env,net,folder,iteration)
    verify_inputs()
    render(folder,args,"试训结束")

