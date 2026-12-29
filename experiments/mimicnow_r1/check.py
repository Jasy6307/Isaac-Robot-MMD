"""Forward-only verification. No imports from the training entry point."""
import sys
sys.dont_write_bytecode = True
from environment import ParallelIris, torch, np, LAB, OUTPUT, BASE_SHA, H5_SHA, LIMIT, verify_inputs
from residual import Residual, advantages, objective
from datetime import datetime
import json
import threading
import hashlib


def fingerprint(net):
    h = hashlib.sha256()
    for name, tensor in net.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    env = ParallelIris(4,2)
    try:
        net = Residual(env.obs.size(1)).eval()
        initial = fingerprint(env.pi), fingerprint(net)
        assert not env.pi.training and not any(p.requires_grad for p in env.pi.parameters())
        assert not set(map(id,net.parameters())).intersection(map(id,env.pi.parameters()))
        assert len(set(map(id,env.data)))==4
        assert env.obs.device.type=="cpu" and not torch.cuda.is_initialized()
        assert env.obs.shape == (4,167)
        workers = set()
        advance = env._advance
        def track(d):
            workers.add(threading.get_ident())
            return advance(d)
        env._advance = track
        ids = torch.arange(4)
        env.data[1].qpos[0] += 1.
        env._observe(ids, fresh=True)
        torch.testing.assert_close(env.base[0],env.base[1],rtol=0,atol=1e-6)
        offset = torch.linalg.vector_norm(env.obs[0,:2]-env.obs[1,:2]).item()
        assert abs(offset-1)<1e-5
        mean = net(env.obs)[0].mean
        assert torch.count_nonzero(mean)==0
        _, r, done, info = env.step(mean)
        assert not done.any() and r[0]>r[1] and info['xy_m'][1]>.95
        penalty = float(r[0]-r[1])
        env.reset(ids)
        reference = np.load(LAB/"runs/20261228_161722_116247/seed0.npy")
        max_diff = 0.
        contacts = 0
        for step in range(1,41):
            dist, value = net(env.obs)
            assert torch.isfinite(value).all() and not dist.mean.any()
            expected = env.default + env.scale*env.base
            _, r, done, info = env.step(dist.mean)
            assert torch.equal(expected,info["target"]) and not done.any()
            assert torch.isfinite(env.obs).all() and torch.isfinite(r).all()
            contacts += int(env.contact[:,:2].sum())
            x = env.data[0].qpos
            pose = np.r_[x[:3],x[[4,5,6,3]],x[7:]]
            max_diff = max(max_diff,float(abs(pose-reference[step]).max()))
        assert contacts>0 and len(workers)==2
        assert max_diff < .001, max_diff
        env.reset(ids,[0,100,500,874])
        action = torch.zeros(4,29)
        action[0,0] = 50.
        before = env.base.clone()
        _, _, done, info = env.step(action)
        assert torch.equal(done,torch.tensor([False,False,False,True]))
        assert env.f.tolist()==[1,101,501,0]
        assert not env.prev[3].any() and not env.delta[3].any()
        assert torch.equal(env.history[3],env.history[3,:1].expand_as(env.history[3]))
        assert info['delta_rad'].abs().max()<=LIMIT
        assert abs((info['target']-env.default-env.scale*before)[0,0].item()-LIMIT)<1.e-6
        env.reset(ids)
        env.data[2].qpos[2] += .4
        _, _, done, info = env.step(torch.zeros(4,29))
        assert done.tolist()==[False,False,True,False] and info["failed"][2]
        assert env.f.tolist()==[1,1,0,1]
        # Synthetic tensor contracts only. No stochastic rollouts or optimization.
        adv, ret = advantages(torch.ones(2,4), torch.zeros(2,4),
                              torch.tensor([[True]*4,[False]*4]),torch.ones(4))
        assert torch.equal(adv[0],torch.ones(4)) and torch.all(adv[1]>1)
        dist,_ = net(env.obs)
        loss = objective(net,env.obs,dist.mean,dist.log_prob(dist.mean).sum(-1),adv[0],ret[0])
        assert torch.isfinite(loss) and not loss.requires_grad
        assert all(p.grad is None for p in list(net.parameters())+list(env.pi.parameters()))
        assert initial == (fingerprint(env.pi),fingerprint(net))
        verify_inputs()
        result=dict(check="passed",mode="forward_only",workers=len(workers),lanes=env.n,
                    obs_dim=env.obs.size(1),base_sha256=BASE_SHA,iris_sha256=H5_SHA,
                    zero_residual_steps=40,max_abs_pose_component_diff=max_diff,
                    one_meter_signal=offset,reward_difference=penalty,foot_contact_samples=contacts,
                    independent_reset=True,params_unchanged=True,updates=0,cuda_initialized=torch.cuda.is_initialized())
        folder = OUTPUT/"checks"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True,exist_ok=False)
        (folder/"result.json").write_text(json.dumps(result,indent=2))
        print(folder,result)
    finally:
        env.close()


if __name__ == "__main__":
    main()

