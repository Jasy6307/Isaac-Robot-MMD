"""D2.0 performance benchmark and guarded training entry."""
import argparse
import json
from pathlib import Path
import os
import random
import statistics
import time
import traceback
from src.d20_monitor import Meter,dashboard,write

BASE=Path(__file__).resolve().parent
RUNS=BASE.parents[1]/'output/mimicnow_h1'
p=argparse.ArgumentParser()
p.add_argument('--run',required=True)
p.add_argument('--suite',default='d20_perf')
p.add_argument('--envs',type=int)
p.add_argument('--wm',type=int)
p.add_argument('--actor',type=int)
p.add_argument('--cycles',type=int,default=6)
p.add_argument('--blocks',type=int)
p.add_argument('--steps',type=int,default=60)
p.add_argument('--clips',nargs='+',default=['L0','L3','L5','M1','M2','M3','M5','M8'])
p.add_argument('--save',action='store_true')
p.add_argument('--audit',action='store_true')
args=p.parse_args()
if not args.run.isidentifier() or not args.suite.isidentifier():
    p.error("Use unique run and suite names")
cfg=BASE/'configs/d20.json'
defaults=json.loads(cfg.read_text()) if cfg.exists() else {}
for k in ('envs','wm','actor','blocks'):
    if getattr(args,k) is None:
        if k not in defaults:p.error('Missing '+k)
        setattr(args,k,defaults[k])
if args.envs<2 or min(args.wm,args.actor,args.cycles,args.blocks)<1 or args.steps<20:
    p.error('Invalid benchmark settings')
folder=RUNS/args.suite/args.run
folder.mkdir(parents=True,exist_ok=False)
(folder/'pid.txt').write_text(str(os.getpid()))
write(folder/'settings.json',json.dumps(vars(args),indent=2))
meter=Meter()
def report(event,note='',**fields):
    item=dict(ts=time.time(),clock=time.strftime('%H:%M:%S'),event=event,note=note,
              n=args.envs,run=args.run,wm=args.wm,actor=args.actor,blocks=args.blocks,**fields)
    with (folder/'events.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(item,ensure_ascii=False)+'\n')
    dashboard(folder.parent)
    print('D20',json.dumps(item),flush=True)

report('startup','初始化',**meter.report())
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app


def gates(e,torch):
    n=e.count
    e.reset()
    zeros=torch.zeros_like(e.previous)
    for _ in range(15):
        t=e.advance(e.state(),zeros,100)
    f=t['contact'].mean(1)
    ratio=f.sum(1)/(sum(v['mass'] for v in e.data['bodies'].values())*9.81)
    if not (torch.isfinite(f).all() and (f>5).all() and (ratio>.80).all() and (ratio<1.20).all()):
        raise ValueError(f"Bad support {f.amin()} {ratio.min()} {ratio.max()}")
    # Interleave airborne and supported rows. Only reset even rows.
    ids=e.ids[::2].contiguous()
    before=e.state().clone()
    init=e.initial[::2].clone()
    init[:,2]+=.18
    e.reset(ids,init)
    after=e.state()
    delta=(before[1::2]-after[1::2]).abs().amax()
    err=(after[::2,:3]-init[:,:3]).abs().amax()
    if err>3e-5:
        raise ValueError(f'Reset pose error {err}')
    for _ in range(3):
        t=e.advance(e.state(),zeros,100)
    f=t['contact'].mean(1)
    if delta>1e-5 or f[::2].abs().max()>1 or f[1::2].min()<5 or (e.frame[::2]!=3).any() or (e.frame[1::2]!=18).any():
        raise ValueError(f"Isolation/contacts {delta} {f[::2].abs().max()} {f[1::2].min()}")
    return dict(sensors=2*n,min_load=float(ratio.min()),max_load=float(ratio.max()),
                airborne_force=float(f[::2].abs().max()),other_state_delta=float(delta),reset_error=float(err))


def run():
    import torch
    from src.parallel_h1 import ParallelH1
    from src.d20_loop import Loop
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    n=args.envs
    e=ParallelH1(n)
    checks=gates(e,torch)
    report('gates','接触与分行重置通过',**checks,**meter.report())
    loop=Loop(e,RUNS,args.blocks,args.clips)
    if args.audit:
        from src.d20_audit import audit
        result=audit(loop,RUNS)
        write(folder/'audit.json',json.dumps(result,indent=2))
        report('audit','重合隔离与逐行终止通过',**meter.report())
        loop.reset(e.ids)
    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter()
    loop.collect(args.steps)
    loop.model_step(args.wm)
    loop.policy_step(args.actor)
    stamp()
    report('warmup','预热完成',**meter.report())
    # Same real:virtual ratio across sizes. Tail batches keep the exact work budget.
    def batches(total,b):
        while total:
            yield min(b,total)
            total-=min(b,total)
    wm_batches=list(batches(n*4,args.wm))
    actor_batches=list(batches(n,args.actor))
    rows=[]
    resets=0
    t0=len(meter.samples)
    for i in range(args.cycles):
        begin=stamp()
        reset,term=loop.collect(args.steps)
        sampled=stamp()
        for size in wm_batches:
            ml,mg=loop.model_step(size)
        fitted=stamp()
        for size in actor_batches:
            al,vl,ag=loop.policy_step(size)
        end=stamp()
        resets+=reset
        if not torch.isfinite(torch.stack([ml,al,vl,mg,ag])).all():
            raise FloatingPointError('Bad optimizer metrics')
        row=dict(seconds=end-begin,collect=sampled-begin,model=fitted-sampled,policy=end-fitted,
                 physics=n*args.steps/(sampled-begin),updates=len(wm_batches)/(fitted-sampled),
                 imagined=n*20/(end-fitted),rate=n*args.steps/(end-begin))
        rows.append(row)
        report('cycle',f'{i+1}/{args.cycles} · {round(row["rate"])} 步/秒',**row,reset=reset,term=term,
               ml=float(ml),al=float(al),vl=float(vl),mg=float(mg),ag=float(ag),**meter.report(t0))
        if meter.read()<.06*meter.total:
            raise MemoryError('Device reserve below safety stop')
    summary={k:statistics.median(x[k] for x in rows) for k in rows[0]}
    peak=meter.report()
    peak['gpu_pct']=meter.report(t0)['gpu_pct']
    if args.save:
        torch.save(loop.checkpoint(),folder/'training.pt')
    summary.update(**peak,passed=True,resets=resets,checks=checks,torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   replay_size=len(loop.replay.blocks)*n*args.steps,wm_steps=len(wm_batches),actor_steps=len(actor_batches))
    report('summary','完整循环中位数',**summary)
    write(folder/'result.json',json.dumps(dict(**vars(args),**summary,cycles_data=rows),indent=2))


code=1
try:
    run()
    code=0
except BaseException as exc:
    traceback.print_exc()
    report('failed',str(exc)[:200])
finally:
    meter.finish(folder/'gpu.json')
    app.close(exit_code=code)
