"""Run U4.4.2b in its own artifact namespace, using the exact U4.4 PPO loop."""
from pathlib import Path
import sys
import bank44
import dash44
from launch44 import verify_splits

def workspace():
    output=bank44.ROOT/'U442b'
    output.mkdir(exist_ok=True)
    bank44.RUN=output
    template=bank44.HERE/'dash442b.html'
    if template.is_file():dash44.TEMPLATE=template
    return output

def run(argv):
    if not __debug__:raise RuntimeError('Run with integrity checks enabled')
    target=workspace()
    import train44
    train44.RUN=target
    sys.argv=['train44.py',*argv]
    args=train44.cli()
    assert args.arms==['CL'] and args.lr>0
    _,meta=bank44.source(args.pilot,False)
    verify_splits(args.pilot,meta)
    plan=dict(launcher=bank44.digest(Path(__file__)),base=bank44.HASH,config={k:v for k,v in vars(args).items() if k not in ('resume','stop_after')})
    dest=target/(args.job+'_launch.json')
    if args.resume:
        assert bank44.read(dest)==plan
    else:
        if dest.exists() or (target/args.job).exists():raise FileExistsError(dest)
        bank44.save(dest,plan)
    bank44.event('note',args.job,f'大型网络 L · 冻结教师 U4.3 · 初始学习率 {args.lr:.6f} · {args.n:,} 并行')
    train44.main()

if __name__=='__main__':run(sys.argv[1:])
