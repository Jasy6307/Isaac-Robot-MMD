"""CPU-only contracts for the IRIS OUT dual pilot."""
import torch
from dual import Dual, MixedStarts, progress, sensitivity


def check():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    sampler = MixedStarts("cpu")
    start, length = sampler.sample(torch.arange(12288),875)
    assert torch.all(start+length==875) and start.min()==0 and start.max()==774
    assert torch.allclose(sampler.counts.float()/12288,torch.tensor([.3,.45,.25]),atol=.02)
    assert (start>=625).sum() >= sampler.counts[2]
    torch.testing.assert_close(progress(torch.tensor([.2,.5,.9]),torch.tensor([.21,.49,.0])),
                               torch.tensor([-.08,.08,.4]))
    net=Dual()
    x=torch.randn(128,169)
    dist,value=net(x)
    assert not dist.mean.any() and not sensitivity(net,x).any()
    assert dist.stddev[0,0]>dist.stddev[0,12]>dist.stddev[0,15]
    dist.log_prob(dist.sample()).mean().backward()
    assert net.actor.direct.weight.grad.abs().max()>0
    assert not any(p.grad is not None for p in net.critic.parameters())
    value.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    print("PASS: starts, terminal times, progress, grouped exploration, actor/critic isolation")


if __name__ == "__main__":
    check()

