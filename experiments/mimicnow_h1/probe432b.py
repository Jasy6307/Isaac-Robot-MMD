"""Parallel offline engineering checks of bounded balance settings. No optimization or updates."""
import sys,os,json,traceback
from pathlib import Path
from itertools import product
from hashlib import sha256
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'

def cases():
    # Four identical cases at different scene offsets for each setting.
    return list(product([.15,.3,.45,.5,.6],[.12,.30,.45,.6],[.009,.018,.027],[.25,.55,.85,1.2]))
def run(out):
    import torch
    from src.parallel_h1 import ParallelH1
    from src.u432 import U431
    from src.u41 import NA,obs
    from src.balance432 import Mechanics,Feedback
    from dancefix_results import FIX,prepare_plan
    from src.motion_library import digest
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    p,refs=prepare_plan('U43',FIX)
    net=U431(Path(p['checkpoint']),'cuda:0')
    config=list(cases())
    keys=list(refs)
    replicas=4
    n=len(keys)*len(config)*replicas
    e=ParallelH1(n)
    device=e.device
    table=[];plans=[]
    mech=Mechanics(device)
    for k in keys:
        ref=torch.as_tensor(refs[k][1],device=device)
        actor=net.bind(ref,e.frame)
        assert actor.active
        table.append(actor.table)
        plans.append(mech.plan(actor.table,actor.sole))
    f=torch.stack(table)
    r=torch.stack(plans)
    count=len(keys)*len(config)
    clips=torch.arange(n,device=device)%len(keys)
    gains=f.new_tensor(config)[torch.arange(n,device=device)//len(keys)%len(config)]
    feedback=Feedback(mech,gains)
    e.initial.copy_(f[clips,0,80:155])
    e.reset()
    s=e.state()
    prev=f.new_zeros(n,NA)
    records=[]
    with torch.no_grad():
        for t in range(180):
            row=f[clips,t]
            nxt=f[clips,t+1]
            x=obs(s,row,prev)
            x.index_fill_(1,actor.index,0.)
            cmd,prev=net.actor.command(net.actor(x),prev,nxt)
            u=feedback.update(s,r[clips,t],r[clips,t+1],cmd)
            step=e.advance(s,(u/e.scale)*e.scale,180)
            feedback.observe(step['contact'].mean(1))
            s=step['s1']
            err=(s[:,:2]-nxt[:,:2]).norm(dim=-1)
            q=(s[:,13:44]-nxt[:,18:49]).abs().rad2deg().mean(1)
            records.append(torch.stack((step['term'].float(),err,q,s[:,7:9].norm(dim=1),feedback.force[:,0],feedback.force[:,1]),1))
            if t%30==29: print('CHECK',t+1,flush=True)
    import numpy as np
    a=torch.stack(records).cpu().numpy().reshape(180,replicas,len(config),4,6)
    assert np.isfinite(a).all()
    # Once the pelvis drops, no further sample enters a score.
    fail=a[...,0]>.5
    steps=np.where(fail.any(0),fail.argmax(0)+1,180)
    active=np.minimum(steps,120)
    passed=(~fail.any(0))&(a[...,2].mean(0)<=10)&(a[...,1].mean(0)<=.15)&(np.quantile(a[...,1],.95,axis=0)<=.30)&(a[-60:,...,3].mean(0)<=.05)&(a[-1,...,1]<=.05)
    meta=[]
    for j,c in enumerate(config):
        meta.append(dict(gains=c,steps=steps[:,j].tolist(),passed=passed[:,j].tolist(),active=active[:,j].sum(1).tolist(),
                         track_xy_cm=(a[:80,:,j,:,1]*100).mean(0).tolist(),end_xy_cm=(a[-1,:,j,:,1]*100).tolist(),first20_xy_cm=float(100*a[:20,:,j,:,1].mean())))
    meta.sort(key=lambda m:(-np.array(m['passed']).sum(),-np.mean(m['active']),m['first20_xy_cm']))
    for m in meta[:8]:print(m['gains'],m['steps'],m['active'],int(np.sum(m['passed'])),flush=True)
    (out/'result.json').write_text(json.dumps(dict(keys=keys,settings=meta,checkpoint=p['sha256'],
        script=digest(Path(__file__)),feedback=digest(Path(__file__).parent/'src/balance432.py')),indent=2))
    assert prepare_plan('U43',FIX)[0]==p

if __name__=='__main__':
    assert sys.argv[1].isidentifier()
    out=root/sys.argv[1]
    out.mkdir(exist_ok=False)
    (out/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        run(out)
        rc=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=rc)
    raise SystemExit(rc)
