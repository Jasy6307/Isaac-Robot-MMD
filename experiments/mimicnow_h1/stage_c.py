"""Standalone Isaac Sim entry point for the Anon H1 basic curriculum."""
import argparse
import os
from pathlib import Path
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--run",required=True)
parser.add_argument("--mode",choices=("probe","train","eval"),required=True)
parser.add_argument("--checkpoint",type=Path)
parser.add_argument("--refine-arms",action="store_true",help="Fit upper-limb tracking corrections on training rollouts")
args = parser.parse_args()
base = Path(__file__).resolve().parent
if not args.run.isidentifier():
    parser.error("Use a new identifier")
dest = base.parents[1]/"output/mimicnow_h1"/args.run
dest.mkdir(parents=True,exist_ok=False)
(dest/"pid.txt").write_text(str(os.getpid()))
print("H1_C_BEGIN",dest,os.getpid(),flush=True)
from isaaclab.app import AppLauncher
app = AppLauncher(dict(headless=True,device="cuda:0",disable_viewport_updates=True,limit_cpu_threads=2)).app
try:
    from src.physx_env import H1PhysX
    import torch
    torch.set_num_threads(2)
    if args.mode=="probe":
        from src.c_reference import reference,seed_target
        e = H1PhysX(4)
        for level in range(3):
            ref = reference(level,e.device)
            init = e.initial.clone()
            init[:,13:44] = ref[0,18:49]
            e.reset(states=init)
            states = []
            for f in range(1,len(ref)):
                target = seed_target(e.state(),ref[f].expand(4,-1),ref.new_tensor([1.6,2.,2.5,3.]))
                t = e.step(target/e.scale,min_height=-10)
                states.append(t["s1"])
            s = torch.stack(states)
            print("PROBE",level,"height",s[:,:,2].amin(0).tolist(),"xy",s[:,:,:2].abs().amax(0).tolist(),
                  "q", (s[:,:,13:44]-ref[1:,None,18:49]).abs().amax(0)[1].tolist(),flush=True)
            torch.save(s.cpu(),dest/f"probe{level}.pt")
    else:
        from src.curriculum import run
        run(args,dest,H1PhysX)
    print("H1_C_FINISH",flush=True)
except BaseException:
    (dest/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
    raise
finally:
    app.close()
