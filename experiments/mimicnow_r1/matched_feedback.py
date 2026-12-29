"""Single-step actor sensitivity on the same zero-residual states, no simulator."""
import json
from pathlib import Path
import sys
import torch
import numpy as np
from residual import Residual
from dual import Dual
from official_base import LIMIT


@torch.no_grad()
def compare(new):
    torch.set_num_threads(1)
    old = new.parent/"20261228_183012_148116"
    baseline = torch.from_numpy(np.load(new/"obs_000000.npy"))
    assert baseline.shape==(875,3,169)
    result={}
    for path,kind in [(old,"single"),(new,"dual")]:
        for iteration in (50,100):
            p=path/f"r1_{iteration:06d}.pt"
            if not p.exists():
                continue
            ck=torch.load(p,map_location="cpu",weights_only=True)
            model=Dual() if kind=="dual" else Residual(167)
            model.load_state_dict(ck["residual"])
            model.eval()
            x=baseline[:,:,:ck["config"]["obs_dim"]]
            def degrees(obs):
                return (LIMIT*model.actor(obs).tanh()).rad2deg()
            y=degrees(x)
            no_xy=x.clone()
            no_xy[:,:,:2]=0
            diff=y-degrees(no_xy)
            def rms(a):
                return a.square().mean().sqrt().item()
            result[f"{kind}_{iteration}"]=dict(rms_deg=rms(y),xy_response_deg=rms(diff),
                legs_xy_response_deg=rms(diff[:,:,:12]),hold_xy_response_deg=rms(diff[775:]),
                mean_joint_bias_fraction=float((rms(y.mean((0,1)))/rms(y))**2))
    (new/"matched_feedback.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    compare(Path(sys.argv[1]))

