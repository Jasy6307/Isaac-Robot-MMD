"""Build D1 data, or evaluate the frozen F1 controller on D2 M1-M8."""
import argparse
import json
import os
from pathlib import Path
import traceback

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'output/mimicnow_h1'
F1=RUNS/'fusion_v1/F1.pt'
EXPECTED='e33b97b05ca08f01ba5ce84dedd88171738242100f2b638c35b3f5de170a7ecc'


def run(folder):
    import numpy as np
    import torch
    from src.motion_library import MotionLibrary,digest
    from src.fusion_io import load_fusion
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.mobility_checks import score
    torch.set_num_threads(2)
    lib=MotionLibrary(folder/'library')
    if digest(F1)!=EXPECTED:
        raise RuntimeError('F1 hash mismatch')
    policy=load_fusion(F1,'cuda:0')
    poses=[]
    class Capture(H1PhysX):
        def step(self,*a,**kw):
            row=super().step(*a,**kw)
            t=self.robot.get_link_transforms()[0].clone()
            t[:,:3]-=self.origins[0]
            poses.append(t)
            return row

    e=Capture(1)
    results={}
    for i in range(1,9):
        key=f'M{i}'
        start=len(poses)
        x,_=lib.get(key)
        ref=torch.tensor(x,device=e.device)
        path=folder/(key+'.pt')
        # Use only the existing PhysX trace recorder, not the squat-specific verdict.
        with torch.no_grad():
            evaluate(e,policy.bind(ref,e.frame),ref,3,path)
        trace=torch.load(path,weights_only=True,map_location='cpu')
        m=score(key,trace,lib)
        m.update(start=start,label=key,name=lib.clips[key]['name'])
        if m['steps']!=len(poses)-start:
            raise RuntimeError('Bad frame count')
        results[key]=m
        print('MOTION',key,m['passed'],m['steps'],m['fail'],flush=True)
        (folder/'metrics.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
    if digest(F1)!=EXPECTED:
        raise RuntimeError('Checkpoint changed')
    np.savez(folder/'actual.npz',poses=torch.stack(poses).cpu().numpy(),names=e.links)
    (folder/'result.json').write_text(json.dumps(dict(checkpoint=str(F1),sha256=EXPECTED,
        manifest_sha256=digest(folder/'library/library.json'),metrics=results),ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--mode',choices=['build','eval'],required=True)
    args=p.parse_args()
    if not args.run.isidentifier():
        p.error('Use a fresh identifier')
    dest=RUNS/args.run
    if args.mode=='build':
        import torch
        from src.motion_library import build
        torch.set_num_threads(2)
        dest.mkdir(exist_ok=False)
        build(dest/'library')
    else:
        if not (dest/'library/library.json').is_file():
            p.error('Build library first')
        with (dest/'sim.pid').open('x') as f:
            f.write(str(os.getpid()))
        from isaaclab.app import AppLauncher
        app=AppLauncher(dict(headless=True,device="cuda:0",disable_viewport_updates=True,limit_cpu_threads=2)).app
        code=1
        try:
            run(dest)
            code=0
        except BaseException:
            traceback.print_exc()
        finally:
            app.close(exit_code=code)
