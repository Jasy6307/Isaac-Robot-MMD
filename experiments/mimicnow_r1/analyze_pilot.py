"""Offline analysis. Pass the diagnostic directory, no simulation required."""
import ast
import json
import sys
from pathlib import Path
import numpy as np
import torch
from residual import Residual
from official_base import O, LIMIT
from diagnose_pilot import PILOT


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def stats(x):
    return dict(mean_abs=float(np.mean(abs(x))), rms=rms(x),
                p95_abs=float(np.percentile(abs(x),95)), peak=float(abs(x).max()))


@torch.no_grad()
def analyze(folder):
    torch.set_num_threads(1)
    source = ast.parse((O/"mimicnow/robot.py").read_text(encoding="utf8"))
    names = next(ast.literal_eval(t.value) for t in source.body if isinstance(t,ast.Assign)
                 and getattr(t.targets[0],"id",None)=="G1_JOINT_NAMES")
    terms = json.loads((folder/"terms.json").read_text())
    logs = [json.loads(l) for l in (PILOT/"metrics.jsonl").read_text().splitlines()]
    out = {}
    nets = {}
    for i in [50,100]:
        net = Residual(167).eval()
        ck = torch.load(PILOT/f"r1_{i:06d}.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(ck["residual"])
        nets[i] = net
        rows = logs[i-50:i]
        out[i] = dict(optimizer_steps=int(ck["optimizer"]["state"][0]["step"]),
                      latent_std=float(net.log_std.exp().mean()),
                      logged_reward=float(np.mean([r["reward"] for r in rows])),
                      logged_xy_m=float(np.mean([r["xy_m"] for r in rows])),
                      completed=sum(r["completed"] for r in rows),
                      failed=sum(r["failures"] for r in rows))
    for i in nets:
        path = folder/f"replay{i}.npz"
        if not path.exists():
            continue
        f = np.load(path)
        raw = f["trace"]
        assert raw.shape == (875,3,167+29+len(terms)+1)
        obs = torch.from_numpy(raw[:,:,:167].copy())
        z = raw[:,:,167:196]
        delta = LIMIT*np.tanh(z)
        ref = np.load(PILOT/f"xy_m_{i:06d}.npy")
        terms_data = raw[:,:,196:-1]
        reward = raw[:,:,-1]
        xy = terms_data[:,:,terms.index("r1_xy")]
        hold = terms_data[:,:,terms.index("r1_hold")]
        assert np.allclose(xy,-.24*f["xy"],atol=1e-6) and not hold[:775].any()
        penalties = terms_data.sum(-1)-reward
        expected = .02*(.1*np.mean((delta/LIMIT)**2,-1)+.2*np.mean((delta/LIMIT-obs[:,:,39:68].numpy())**2,-1))
        assert np.allclose(penalties,expected,atol=2e-6)
        assert np.allclose(nets[i].actor(obs).numpy(),z,atol=1e-5)
        deg = np.rad2deg(delta)
        def effect(cols,factor=0):
            o = obs.clone()
            o[:,:,cols] *= factor
            return np.rad2deg(LIMIT*nets[i].actor(o).tanh().numpy()-delta)
        dist = nets[i](obs)[0]
        prev = torch.distributions.Normal(torch.zeros_like(dist.mean),np.exp(-2.3))
        def kl(a,b):
            return torch.distributions.kl_divergence(a,b).sum(-1).mean().item()
        out[i].update(
            replay_mean_cm=float(f["xy"].mean()*100), replay_final_cm=float(f["xy"][-1].mean()*100),
            original_mean_cm=float(ref.mean()*100), original_final_cm=float(ref[-1].mean()*100),
            per_step_seed_std_rms_deg=rms(deg.std(axis=1)),
            input_xy_rms=rms(obs[:,:,:2].numpy()), input_base_rms=rms(obs[:,:,10:39].numpy()),
            input_norm_rms=rms(obs[:,:,68:].numpy()),
            max_xy_replay_error_m=float(np.max(abs(f["xy"]-ref))),
            degrees=stats(deg),legs_deg=stats(deg[:,:,:12]),hold_deg=stats(deg[775:]),
            xy_removed_deg=stats(effect(slice(2))),xy_reversed_deg=stats(effect(slice(2),-1)),
            velocity_removed_deg=stats(effect(slice(2,4))), base_removed_deg=stats(effect(slice(10,39))),
            normalized_obs_removed_deg=stats(effect(slice(68,None))),
            joint_rms_deg={k:rms(deg[:,:,j]) for j,k in enumerate(names)},
            joint_bias_energy_fraction=rms(deg.mean(axis=(0,1)))**2/rms(deg)**2,
            kl_zero_to_current=kl(prev,dist),kl_50_to_100=kl(nets[50](obs)[0],nets[100](obs)[0]),
            total_reward=float(reward.mean()),hold_extra_active=float(hold[775:].mean()),
            residual_penalty=float(penalties.mean()),
            weighted_terms_per_step={k:float(terms_data[:,:,j].mean()) for j,k in enumerate(terms)})
    csv = folder/"fixed100.csv"
    if csv.exists():
        v = np.genfromtxt(csv,delimiter=",",names=True)
        out["frozen_sampling"]={k:float(v[k].mean()) for k in v.dtype.names[1:]}
        out["frozen_sampling"].update(
            rms_sample_deg=float(np.rad2deg(rms(v["sampled_rms"]))),
            rms_mean_deg=float(np.rad2deg(rms(v["mean_rms"]))),
            median_block_ev=float(np.median(v["explained_variance"])),
            within_time_adv_variance_fraction=float(np.sum(v["within_adv_sd"]**2)/np.sum(v["adv_sd"]**2)))
    for group in ("actor","critic"):
        first,last = [torch.cat([p.flatten() for p in getattr(net,group).parameters()]) for net in nets.values()]
        out[100][group+"_relative_change_since_50"]=float((last-first).norm()/first.norm())
    for i in (50,100):
        out[i]["xy_reward_logged_mean"]=-.24*out[i]["logged_xy_m"]
        out[i]["completion_spikes"]={r["iteration"]:r["completed"] for r in logs[i-50:i] if r["completed"]>10000}
    (folder/"analysis.json").write_text(json.dumps(out,indent=2))
    for i,r in out.items():
        print(i,{k:v for k,v in r.items() if not isinstance(v,dict)})
        if "degrees" in r:
            print({k:v for k,v in r.items() if isinstance(v,dict) and len(v)<6})
            print(sorted(r["joint_rms_deg"].items(),key=lambda t:-t[1])[:4])
            print(r["weighted_terms_per_step"])


if __name__=="__main__":
    analyze(Path(sys.argv[1]))

