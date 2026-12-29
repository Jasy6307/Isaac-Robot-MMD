"""Run the L3-L5 curriculum in headless Isaac Sim."""
import argparse
from pathlib import Path
import os
import traceback

p = argparse.ArgumentParser()
p.add_argument("--mode",choices=["probe","train","eval"],required=True)
p.add_argument("--run",required=True)
p.add_argument("--checkpoint",type=Path,default=Path("output/mimicnow_h1/stage_c_resume02/L2.pt"))
args = p.parse_args()
if not args.run.isidentifier():
    p.error("Use a fresh run identifier")
dest = Path(__file__).resolve().parents[2]/"output/mimicnow_h1"/args.run
dest.mkdir(parents=True,exist_ok=False)
(dest/"pid.txt").write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app = AppLauncher(dict(headless=True,device="cuda:0",disable_viewport_updates=True,limit_cpu_threads=2)).app
code = 0
try:
    import torch
    torch.set_num_threads(2)
    from src.physx_env import H1PhysX
    from src.lower import reference,demo
    if args.mode=="probe":
        from src.lower_probe import probe
        probe(H1PhysX(12),dest)
    else:
        from src.lower_train import run
        run(args,dest,H1PhysX)
except BaseException:
    (dest/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
    code = 1
finally:
    app.close(exit_code=code)
