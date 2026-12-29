"""Read-only, fixed pilot diagnosis. Never constructs a trainer or optimizer."""
import argparse
from datetime import datetime
import json
import sys
import traceback
from types import SimpleNamespace
from official_base import ROOT, OUTPUT, verify_inputs, BASE_SHA, H5_SHA, LIMIT
from train import Probe

PILOT = OUTPUT/"physx/train/20261228_183012_148116"


class Recorder(Probe):
    def __init__(self, *args):
        super().__init__(*args)
        self.frames = []

    def train_mode(self):
        self.net.eval()

    def step(self, action):
        import torch
        old = self.env.obs[:3].clone()
        obs, reward, done, info = super().step(action)
        terms = self.env.raw.reward_manager._step_reward[:3] * self.env.raw.step_dt
        self.frames.append(torch.cat([old, action[:3], terms, reward[:3,None]], dim=1))
        return obs, reward, done, info


def sample(env, net, folder, names):
    """One fixed stochastic policy. Reconstruct 40-step GAE without an update."""
    import torch
    import numpy as np
    from residual import advantages
    env.reset()
    rows = []
    for block in range(22):
        batch = []
        for _ in range(40):
            dist, v = net(env.obs)
            a = dist.sample()
            _, r, done, info = env.step(a)
            terms = env.raw.reward_manager._step_reward * env.raw.step_dt
            batch.append((r, v, done, terms[:,names.index("r1_xy")].clone(),
                          terms[:,names.index("r1_hold")].clone(), info["xy_m"],
                          (LIMIT*a.tanh()).square().mean(-1),
                          (LIMIT*dist.mean.tanh()).square().mean(-1)))
        r,v,done,x,h,err,sq,mu = map(torch.stack,zip(*batch))
        adv,ret = advantages(r,v,done,net(env.obs)[1])
        zero = torch.zeros_like(v)
        contribution,_ = advantages(x+h,zero,done,zero[-1])
        def sd(a):
            return a.std(unbiased=False)
        def within(a):
            return sd(a-a.mean(1,keepdim=True))
        rows.append([block,r.mean(),x.mean(),h.mean(),err.mean(),sq.mean().sqrt(),mu.mean().sqrt(),
                     sd(adv),within(adv),sd(contribution),within(contribution),
                     sd(v),sd(ret),1-sd(ret-v).square()/sd(ret).square(),done.sum()])
        rows[-1] = [float(x) for x in rows[-1]]
        (folder/"blocks.json").write_text(json.dumps(rows))
        print("Fixed-policy probe",block,flush=True)
    np.savetxt(folder/"fixed100.csv",np.asarray(rows,dtype=float),delimiter=",",
               header="block,r,xy,hold,error,sampled_rms,mean_rms,adv_sd,within_adv_sd,xy_hold_gae_sd,within_xy_hold_gae_sd,value_sd,return_sd,explained_variance,done",comments="")


def run():
    import numpy as np
    import torch
    from physx_env import create
    from residual import Residual
    args = SimpleNamespace(**json.loads((PILOT/"config.json").read_text()))
    args.start_training, args.validate_only, args.iterations = False, True, None
    assert args.dynamics=="official" and args.base_sha256==BASE_SHA and args.h5_sha256==H5_SHA
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    folder = OUTPUT/"diagnosis"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    print("DIAG",folder,flush=True)
    env = create(args,folder)
    try:
        net = Residual(167).to(env.device).requires_grad_(False).eval()
        names = list(env.raw.reward_manager.active_terms)
        (folder/"terms.json").write_text(json.dumps(names))
        sample_only = "--sample-only" in sys.argv
        for i in ((100,) if sample_only else (50,100)):
            ck = torch.load(PILOT/f"r1_{i:06d}.pt",map_location="cpu",weights_only=True)
            assert ck["config"]["backend"]==args.backend and ck["iteration"]==i
            net.load_state_dict(ck["residual"])
            assert not any(p.requires_grad for p in [*net.parameters(),*env.pi.parameters()])
            if sample_only:
                break
            probe = Recorder(env,net,i)
            records = env.ctrl.validate_seeds(probe,probe,[42,43,44])
            xy = torch.stack(probe.xy).cpu().numpy()
            saved = np.load(PILOT/f"xy_m_{i:06d}.npy")
            print("Replay",i,xy.shape,"max difference",np.abs(saved-xy).max(),flush=True)
            np.savez(folder/f"replay{i}.npz",trace=torch.stack(probe.frames).cpu().numpy(),xy=xy)
            (folder/f"validation{i}.json").write_text(json.dumps(records))
        with torch.no_grad():
            sample(env,net,folder,names)
        verify_inputs()
        print("DONE",flush=True)
    finally:
        env.close()


if __name__=="__main__":
    verify_inputs()
    sys.path.insert(0,str(ROOT))
    from isaaclab.app import AppLauncher
    from source import sim_compat
    parser=argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    launch=parser.parse_args(["--device","cuda:0"])
    launch.headless=True
    sim_compat.prepare_launcher_args(launch,default_visualizer="none")
    launcher=AppLauncher(launch)
    try:
        run()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        launcher.app.close()

