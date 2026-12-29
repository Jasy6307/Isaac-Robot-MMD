"""Headless H1 physics verification, no optimizer or policy training."""
import argparse
import json
import os
from pathlib import Path
import traceback

parser = argparse.ArgumentParser()
parser.add_argument("--envs",type=int,choices=(1,4),required=True)
parser.add_argument("--run",required=True)
args = parser.parse_args()
base = Path(__file__).resolve().parent
if not args.run.isidentifier():
    parser.error("Use a single run identifier")
dest = base.parents[1]/"output/mimicnow_h1"/args.run
dest.mkdir(parents=True,exist_ok=False)
(dest/"pid.txt").write_text(str(os.getpid()))
print("H1_BEGIN",dest,os.getpid(),flush=True)
from isaaclab.app import AppLauncher
app = AppLauncher(dict(headless=True,device="cuda:0",disable_viewport_updates=True,limit_cpu_threads=2)).app
try:
    from src.physx_env import H1PhysX
    from tests.physics_checks import verify
    env = H1PhysX(args.envs)
    print("H1_READY",env.count,env.gpu,env.device,flush=True)
    result = verify(env,dest)
    (dest/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print("H1_PASS",flush=True)
except BaseException:
    (dest/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
    traceback.print_exc()
    raise
finally:
    app.close()
