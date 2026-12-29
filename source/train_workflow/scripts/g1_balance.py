"""Audit a prepared G1/G1+ reference. Only explicit checkpoint replay starts Kit."""
import argparse
from pathlib import Path
import numpy as np
from source.train_workflow.utils.grounding.balance import run_balance
from source.train_workflow.utils.grounding.motion import read_motion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,required=True)
    parser.add_argument("--targets", type=Path,required=True)
    parser.add_argument("--robot", type=Path,required=True)
    parser.add_argument("--output-dir", type=Path,required=True)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--balance-checkpoint", type=Path, help="Optional matching policy for paired play only")
    parser.add_argument("--balance-seeds", type=int, nargs="+", default=[42,43,44])
    parser.add_argument("--accept-eula", action="store_true")
    parser.add_argument("--body-proxy", type=Path,
                        help="G1 O6 body USD for collision rollback on a prepared reference. Still requires full mesh validation.")
    parser.add_argument("--device", default="cpu", help="Device for body proxy checks")
    parser.add_argument("--workers", type=int,default=1)
    parser.add_argument("--friction", type=float,default=.65)
    parser.add_argument("--interval",type=int,nargs=2,help="Only repair windows intersecting [start,end) frames")
    args = parser.parse_args()
    if args.body_proxy and not args.repair:
        parser.error("--body-proxy requires --repair")
    if args.balance_checkpoint and (not args.repair or not args.balance_checkpoint.is_file() or
                                    len(set(args.balance_seeds)) != len(args.balance_seeds)):
        parser.error("Paired replay requires --repair, an existing checkpoint and unique seeds")
    motion = read_motion(args.input)
    with np.load(args.targets) as data:
        desired = np.column_stack([data[k+"_desired"] for k in ("left","right")])
    checker,trial,report = run_balance(motion,args.robot,desired,args.output_dir,repair=args.repair,
                             workers=args.workers,friction=args.friction,interval=args.interval,
                             body_proxy=args.body_proxy,device=args.device)
    if args.balance_checkpoint:
        from .compare_dance_auto import Run
        from ..utils.grounding.support_replay import paired_replay
        if not report["after"]["geometry_passed"]:
            raise RuntimeError("Candidate geometry rejected before replay")
        run = Run(args.output_dir.resolve()/"replay", args.accept_eula)
        replay = paired_replay(run, checker, trial, args.balance_checkpoint, args.balance_seeds)
        run.report("balance_replay", replay)
        print("Paired contact gate:", replay["passed"])
    for key in ("before","after"):
        if key in report:
            print(key,{k:v for k,v in report[key].items() if k!="failed_ranges"})


if __name__=="__main__":
    main()

