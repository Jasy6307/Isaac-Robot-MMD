"""Offline COM and contact checks from a complete six-task replay."""
import argparse
import json
from pathlib import Path
import torch
from src.kinematics import Kinematics
from src.robot import load
from .physics_checks import rotation


def check(folder):
    data = load()
    fk = Kinematics(data).float()
    mass = torch.tensor([data["bodies"][n]["mass"] for n in fk.names])
    com = torch.tensor([data["bodies"][n]["com"] for n in fk.names])
    results = json.loads((folder/"result.json").read_text(encoding="utf8"))
    report = {}
    for i,steps in enumerate((210,240,300,240,300,360)):
        key = f"policy5_L{i}"
        t = torch.load(folder/(key+".pt"),map_location="cpu",weights_only=True)
        s = t["s1"]
        if not results["checks"][key]["passed"] or len(s)!=steps or t["term"].any():
            raise RuntimeError(key+" incomplete")
        torch.testing.assert_close(t["s"][1:],s[:-1],atol=1e-6,rtol=0)
        if i<3:
            continue
        x = s.flatten(0,1)
        p,r,*_ = fk(x[:,:3],rotation(x[:,3:7]),x[:,7:10],x[:,10:13],x[:,13:44],x[:,44:])
        center = ((p+(r@com[...,None]).squeeze(-1))*mass[None,:,None]).sum(1)/mass.sum()
        center = center.view(steps,-1,3)
        support = t["contact"][...,2].mean(2)>5
        events = []
        for row in range(s.shape[1]):
            mask = ~support[:,row]
            periods = []
            for side in range(2):
                edge = torch.diff(torch.nn.functional.pad(mask[:,side].int(),(1,1)))
                for start,end in zip((edge==1).nonzero().flatten(),(edge==-1).nonzero().flatten()):
                    periods.append((int(start),int(end),("left","right")[side]))
            events.append(sorted(periods))
        report[i] = dict(min_y=center[:,:,1].amin(0).tolist(),max_y=center[:,:,1].amax(0).tolist(),
                         min_z=center[:,:,2].amin(0).tolist(),swing_by_env=events,
                         end_foot_shift_m=(t["sole"][-1]-t["sole"][0])[...,:2].norm(dim=-1).max().item())
        if i==5 and any([s for _,_,s in periods]!=["right","left"]*2 for periods in events):
            raise RuntimeError(f"Unexpected contact transitions {events}")
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    print(json.dumps(check(parser.parse_args().folder),indent=2))
