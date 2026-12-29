"""Run a frozen conditional controller on saved L0–L5 and T1–T8 references in Isaac Sim."""
import argparse
import json
import os
import traceback
from hashlib import sha256
from pathlib import Path

runs = Path(__file__).resolve().parents[2] / "output/mimicnow_h1"
parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True)
parser.add_argument("--mobile",action="store_true")
parser.add_argument("--holdout",action="store_true")
parser.add_argument("--u2",action="store_true")
parser.add_argument("--u3",action="store_true")
parser.add_argument("--timing",choices=["train","blind","speed"])
parser.add_argument("--blind",action="store_true")
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--references", type=Path, default=runs/"fusion_v1")
args = parser.parse_args()
if args.u3:
    args.u2=True
if args.timing:
    assert args.u3 and not (args.mobile or args.holdout or args.blind)
    args.blind=True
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
    from src.unified import Unified
    from src.fusion_checks import score_folder
    torch.set_num_threads(2)
    if args.u2:
        from src.u2 import U2
        if args.u3:
            from src.u3 import U3 as U2
        policy=U2(args.checkpoint,'cuda:0')
        assert sha256(args.checkpoint.read_bytes()).hexdigest()==json.loads((args.checkpoint.parent/'train.json').read_text())['sha256']
    else:
        policy = Unified(args.checkpoint,"cuda:0")
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    frames = []

    class RecordedEnv(H1PhysX):
        def step(self,*a,**kw):
            result = super().step(*a,**kw)
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:,:3] -= self.origins[0]
            frames.append(pose)
            return result

    if args.mobile or args.holdout or args.blind:
        from src.motion_library import MotionLibrary
        from src.mobility_checks import score
        import shutil
        source=runs/('U1_holdout_v1/library' if args.holdout else 'stage_d_m01/library')
        if args.blind:
            assert args.u2 and not args.holdout
            source=runs/'U2_blind/library'
            if args.timing:source=runs/('U3_'+args.timing)/'library'
        manifest=sha256((source/'library.json').read_bytes()).hexdigest()
        if args.holdout:
            assert manifest=='9b42d109e6a030c0325b3912c6d756784fc80a0f6ed53b55b895544cd27ce0a7'
            if not args.u2:assert digest==json.loads((source/'library.json').read_text(encoding='utf8'))['checkpoint_sha256']
        if args.timing:
            assert manifest==dict(train='1c9b78284543591d49ee7f820d0b526600949c5879a8deda66cc0caa65c8276b',blind='9051c1b4278ba4307cf84c1501178a4c0106f0d8f3abc403cacbdcb5f2687a37',speed='a947e5f4bee2e8ed2093ea88e874412cae77e3bdd86d37b399b1388e44d0b98c')[args.timing]
        elif args.blind:
            assert manifest=='051da4dc9dd4a94476ecc8091f80b5f4d504c883e459074c570365f90e4be77a'
        shutil.copytree(source,out/'library')
        lib=MotionLibrary(out/'library')
        env=RecordedEnv(1)
        metrics={}
        for key in (list(lib.clips) if args.holdout or args.blind else ['M'+str(i) for i in range(1,9)]):
            ref=torch.tensor(lib.get(key)[0],device=env.device)
            path=out/(key+'.pt')
            start=len(frames)
            evaluate(env,policy.bind(ref,env.frame),ref,3,path)
            opts={k:lib.clips[key][k] for k in ('family','heading')} if args.holdout or args.blind else {}
            m=score(key,torch.load(path,map_location='cpu',weights_only=True),lib,**opts)
            m.update(mix=policy.mix,manifest=manifest,flip=getattr(policy,'flip',False))
            m.update(start=start,label=key,name=lib.clips[key]['name'])
            assert m['steps']==len(frames)-start
            metrics[key]=m
            print('RESULT',key,m['passed'],m['steps'],m['fail'],flush=True)
        assert sha256(args.checkpoint.read_bytes()).hexdigest()==digest
        np.savez(out/'actual.npz',poses=torch.stack(frames).cpu().numpy(),names=env.links)
        (out/'result.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),sha256=digest,metrics=metrics),indent=2,ensure_ascii=False),encoding='utf8')
        return 0 if all(m['passed'] for m in metrics.values()) else 2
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
    assert sha256(args.checkpoint.read_bytes()).hexdigest()==digest
    return 0 if passed else 2


code = 1
try:
    code = main()
except BaseException:
    (out/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
finally:
    app.close(exit_code=code)
