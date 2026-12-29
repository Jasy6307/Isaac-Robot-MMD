"""PPO operates on Gaussian latent actions. The environment bounds corrections with tanh."""
import torch
from torch import nn
from torch.distributions import Normal


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        def mlp(out):
            return nn.Sequential(nn.Linear(width,128), nn.SiLU(), nn.Linear(128,64),
                                 nn.SiLU(), nn.Linear(64,out))
        self.actor = mlp(29)
        self.critic = mlp(1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((29,), -2.3))

    def forward(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-5,0).exp()), self.critic(obs).squeeze(-1)


@torch.no_grad()
def advantages(rewards, values, done, bootstrap, gamma=.99, lam=.95):
    gae = torch.zeros_like(bootstrap)
    result = torch.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        live = (~done[t]).float()
        delta = rewards[t] + gamma*live*bootstrap - values[t]
        gae = delta + gamma*lam*live*gae
        result[t] = gae
        bootstrap = values[t]
    return result, result + values


def objective(net, obs, latent, old_logp, advantage, returns):
    dist, value = net(obs)
    ratio = (dist.log_prob(latent).sum(-1)-old_logp).exp()
    surrogate = torch.minimum(ratio*advantage, ratio.clamp(.8,1.2)*advantage)
    return -surrogate.mean() + .5*(value-returns).square().mean() - .001*dist.entropy().sum(-1).mean()

