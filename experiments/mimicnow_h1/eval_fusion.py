"""Run F1 on saved L0–L5 and T1–T8 references in Isaac Sim."""
import argparse
import json
import os
import traceback
from hashlib import sha256
from pathlib import Path

runs = Path(__file__).resolve().parents[2] / "output/mimicnow_h1"
parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True)
parser.add_argument("--checkpoint", type=Path, default=runs/"fusion_v1/F1.pt")
parser.add_argument("--references", type=Path, default=runs/"fusion_v1")
args = parser.parse_args()
if not args.run.isidentifier():
    parser.error("Use a fresh run identifier")
out = runs/args.run
out.mkdir(exist_ok=False)
(out/"pid.txt").write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app = AppLauncher(dict(headless=True, device="cuda:0", disable_viewport_updates=True, limit_cpu_threads=2)).app


def main():
    import torch
    import numpy as np
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.fusion_io import load_fusion
    from src.fusion_checks import score_folder
    torch.set_num_threads(2)
    policy = load_fusion(args.checkpoint,"cuda:0")
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    frames = []

    class RecordedEnv(H1PhysX):
        def step(self,*a,**kw):
            result = super().step(*a,**kw)
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:,:3] -= self.origins[0]
            frames.append(pose)
            return result

    env = RecordedEnv(3)
    passed = True
    for group,levels in [("L",range(6)),("T",range(1,9))]:
        dest = out/group
        dest.mkdir()
        frames.clear()
        metrics = {}
        for k in levels:
            ref = torch.load(args.references/group/f"ref{k}.pt",weights_only=True,map_location=env.device)
            torch.save(ref.cpu(),dest/f"ref{k}.pt")
            # T uses only the lower-body trace collector. Its gates are defined in score_folder.
            result = evaluate(env,policy.bind(ref,env.frame),ref,k if group=="L" else 3,dest/f"actual{k}.pt")
            item = dict(steps=result["steps"],planned=len(ref)-1,terminated="reason" in result)
            if group=="L":
                item.update(result)
            metrics[str(k)] = item
            print("COLLECT",group,k,item["steps"],flush=True)
        np.savez(dest/"actual.npz",poses=torch.stack(frames).cpu().numpy(),names=env.links)
        report = dict(checkpoint=str(args.checkpoint.resolve()),sha256=digest,metrics=metrics)
        (dest/"result.json").write_text(json.dumps(report,indent=2))
        if group=="T":
            report = score_folder(dest)
            (dest/"scores.json").write_text(json.dumps(report,indent=2))
        for k,item in report["metrics"].items():
            print("RESULT",group,k,item["passed"],flush=True)
            passed = passed and item["passed"]
    return 0 if passed else 2


code = 1
try:
    code = main()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
finally:
    app.close(exit_code=code)
