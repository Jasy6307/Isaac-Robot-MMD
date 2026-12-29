"""Explicit opt-in only. CLI checks happen before importing Isaac Lab."""
import argparse
from datetime import datetime
import json
import re
import sys
from official_base import ROOT, OUTPUT, BASE_SHA, H5_SHA, LIMIT, verify_inputs


def options(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start-training", action="store_true")
    mode.add_argument("--validate-only", action="store_true")
    parser.add_argument("--residual", help="PhysX R1 checkpoint for validation only")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--validate-every", type=int, default=750)
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pd", choices=("mimicnow", "deploy"), default="mimicnow")
    parser.add_argument("--dynamics", choices=("g1plus", "official"), default="g1plus")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.dual and args.dynamics != "official":
        parser.error("--dual requires --dynamics official")
    if args.validate_every < 1:
        parser.error("Positive validation interval required")
    if args.dynamics == "official" and args.pd != "mimicnow":
        parser.error("Official dynamics require MimicNow gains")
    if args.start_training and (not args.iterations or args.iterations < 1 or args.residual):
        parser.error("Training requires positive --iterations and no --residual")
    if args.validate_only and args.iterations is not None:
        parser.error("Validation takes no --iterations")
    if args.envs is None:
        args.envs = 3 if args.validate_only else 12288
    if args.envs < 3 or not re.fullmatch(r"cuda:[0-9]+", args.device):
        parser.error("Require at least 3 environments and cuda:N")
    return args


class Probe:
    """Thin adapter for the V5 controller's inference runner and vector wrapper."""
    def __init__(self, env, net, iteration):
        self.env, self.net = env, net
        self.alg = self
        self.current_learning_iteration = iteration
        self.xy = []
        self.speed = []
        self.inputs = []

    def get_inference_policy(self, device):
        self.net.eval()
        return lambda obs: self.net(obs)[0].mean

    def train_mode(self):
        self.net.train()

    def get_observations(self):
        return self.env.get_observations()

    def step(self, action):
        if getattr(self.env,"dual",False):
            self.inputs.append(self.env.obs[:3].clone())
        obs, reward, done, info = self.env.step(action)
        self.xy.append(info["xy_m"][:3].clone())
        self.speed.append(self.env.raw._r1_speed[:3].clone())
        return obs, reward, done, info


def validate(env, net, folder, iteration):
    import torch
    probe = Probe(env, net, iteration)
    records = env.ctrl.validate_seeds(probe, probe, [42, 43, 44])
    trace = torch.stack(probe.xy).cpu()
    speed = torch.stack(probe.speed).cpu()
    import numpy as np
    np.save(folder / f"xy_m_{iteration:06d}.npy", trace.numpy())
    np.save(folder / f"speed_mps_{iteration:06d}.npy", speed.numpy())
    if probe.inputs:
        from dual import sensitivity
        with torch.no_grad():
            x = torch.stack(probe.inputs)
            values = sensitivity(net,x).tolist()
            np.save(folder/f"obs_{iteration:06d}.npy",x.cpu().numpy())
            (folder/f"feedback_{iteration:06d}.json").write_text(json.dumps(
                dict(zip(("actor_rms_deg","xy_response_deg","peak_deg"),values))))
    for i, record in enumerate(records):
        steps = round(record["results"][0]["reached_s"] / env.raw.step_dt)
        xy = trace[:steps, i]
        record["r1_observed_steps"] = len(xy)
        record["r1_6s_m"] = xy[299].item() if len(xy) >= 300 else None
        record["r1_xy"] = None
        if record["completed"] and len(xy) == 875:
            record["r1_xy"] = dict(mean_m=xy.mean().item(), p95_m=xy.quantile(.95).item(),
                                   final_m=xy[-1].item(), dance_mean_m=xy[:775].mean().item(),
                                   dance_end_m=xy[774].item(), hold_mean_m=xy[775:].mean().item(),
                                   hold_speed_mps=speed[775:875,i].mean().item())
    path = folder / f"validation_{iteration:06d}.json"
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(path, flush=True)
    env.get_observations()  # controller restored the training scene in its finally block


def run(args):
    import torch
    from physx_env import create, BACKEND
    from residual import Residual, advantages, objective
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    kind = "validation" if args.validate_only else "train"
    folder = OUTPUT / "physx" / kind / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    from progress_page import render
    render(folder, args, "初始化")
    env = create(args, folder)
    try:
        if args.dual:
            from dual import Dual, SPEC, train_dual
            net = Dual().to(env.device)
        else:
            net = Residual(env.obs.size(1)).to(env.device)
        backend = BACKEND if args.dynamics == "g1plus" else "r1-physx-official-50hz-v1"
        config = dict(**vars(args), backend=backend, base_sha256=BASE_SHA, h5_sha256=H5_SHA,
                      limit_rad=LIMIT, obs_dim=env.obs.size(1), horizon=40, epochs=4, minibatches=8,
                      physics_hz=200, control_hz=50, reward=env.ctrl.report["reward_contract"])
        if args.dual:
            config["dual_settings"] = SPEC
        (folder/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        iteration = 0
        if args.residual:
            ck = torch.load(args.residual, map_location="cpu", weights_only=True)
            if ck["config"].get("pd", "deploy") != args.pd:
                raise ValueError("Incompatible PD gains")
            for key in ("backend", "base_sha256", "h5_sha256", "limit_rad", "obs_dim"):
                if ck["config"].get(key) != config[key]:
                    raise ValueError(f"Incompatible checkpoint: {key}")
            net.load_state_dict(ck["residual"], strict=True)
            iteration = ck["iteration"]
        render(folder, args, "整段验收")
        validate(env, net, folder, iteration)
        if args.validate_only:
            render(folder, args, "验收结束")
            return
        if args.dual:
            return train_dual(env,net,folder,config,validate,args,render)
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        trainable = {id(p) for g in opt.param_groups for p in g['params']}
        if any(p.requires_grad or id(p) in trainable for p in env.pi.parameters()):
            raise RuntimeError("Frozen policy entered optimizer")
        for iteration in range(1,args.iterations+1):
            samples = []
            with torch.no_grad():
                for _ in range(config["horizon"]):
                    obs = env.obs.clone()
                    dist, value = net(obs)
                    action = dist.sample()
                    _, reward, done, info = env.step(action)
                    samples.append((obs,action,dist.log_prob(action).sum(-1),value,reward,
                                    done,info["xy_m"],info["failed"]))
                obs, action, logp, value, reward, done, xy, failed = map(torch.stack,zip(*samples))
                adv, ret = advantages(reward,value,done,net(env.obs)[1])
                adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
                batch = [x.flatten(0,1) for x in (obs,action,logp,adv,ret)]
            for _ in range(config["epochs"]):
                for ix in torch.randperm(len(batch[0]), device=env.device).chunk(config["minibatches"]):
                    loss = objective(net,*(x[ix] for x in batch))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Invalid PPO loss")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
            row = dict(iteration=iteration,reward=reward.mean().item(),xy_m=xy.mean().item(),
                       failures=failed.sum().item(),completed=(done & ~failed).sum().item())
            print(row,flush=True)
            with (folder/"metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row)+"\n")
            if iteration % 50 == 0 or iteration == args.iterations:
                verify_inputs()
                torch.save(dict(residual=net.state_dict(),optimizer=opt.state_dict(),config=config,
                                iteration=iteration),folder/f"r1_{iteration:06d}.pt")
            render(folder, args, "残差训练")
            if iteration % args.validate_every == 0 or iteration == args.iterations:
                render(folder, args, "整段验收")
                validate(env, net, folder, iteration)
        verify_inputs()
        render(folder, args, "试训结束")
    except Exception:
        render(folder, args, "运行异常")
        raise
    finally:
        env.close()


def main():
    args = options()
    verify_inputs()
    sys.path.insert(0, str(ROOT))
    from isaaclab.app import AppLauncher
    from source import sim_compat
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    launch = parser.parse_args(["--device", args.device])
    launch.headless = True
    sim_compat.prepare_launcher_args(launch, default_visualizer="none")
    launcher = AppLauncher(launch)
    try:
        run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()

