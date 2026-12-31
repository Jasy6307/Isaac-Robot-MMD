"""Independent 120Hz diagnostic. Known efforts in isolated elevated instances only."""
from pathlib import Path
import os,sys,traceback
from bank466 import U as BANK,save
def run(out):
    import torch,numpy as np
    from src.parallel_h1 import ParallelH1
    e=ParallelH1(60)
    r=e.robot
    print([k for k in dir(r) if 'force' in k or 'effort' in k or 'torque' in k],flush=True)
    joints=list(range(5,11))+list(range(18,24))
    q=e.initial.clone()
    q[:,2]+=3
    for i in (8,21):q[:,13+i]=.55
    ids=e.ids
    def projected():return r.get_dof_projected_joint_forces()[:,e.read_order].clone()
    rows=torch.arange(60,device=e.device)
    cols=torch.tensor(joints,device=e.device).repeat_interleave(5)
    known=torch.tensor([-120.,-20.,0.,20.,120.],device=e.device).repeat(12)
    req=torch.zeros(60,31,device=e.device)
    req[rows,cols]=known
    gpu=e.device
    values={}
    for mode in ['implicit','explicit']:
        if mode=='explicit':
            for name in ('stiffnesses','dampings'):
                v=getattr(r,'get_dof_'+name)()
                getattr(r,'set_dof_'+name)(torch.zeros_like(v),ids.to(v.device))
                assert getattr(r,'get_dof_'+name)().abs().max()==0
        e.reset(states=q)
        if mode=='implicit':
            target=(q[:,13:44]+req/600).clamp(e.limits[:,0],e.limits[:,1])
            r.set_dof_position_targets(target[:,e.write_order].contiguous(),ids)
        else:r.set_dof_actuation_forces(req[:,e.write_order].contiguous(),ids)
        e.sim.step(render=False)
        applied=r.get_dof_actuation_forces()[:,e.read_order].clone()
        tau=projected()
        assert torch.isfinite(tau).all()
        assert torch.allclose(applied,req if mode=='explicit' else torch.zeros_like(req))
        print(mode,'input',applied.abs().max().item(),'projected',tau.abs().max().item(),flush=True)
        values[mode]=dict(input=applied[rows,cols].tolist(),sensor=tau[rows,cols].tolist(),peak=float(tau.abs().max()))
    save(out/'calibration.json',dict(joints=joints,dt=e.dt,levels=known.tolist(),readings=values))
if __name__=='__main__':
    out=BANK.parent/'U470'/sys.argv[1];out.mkdir()
    (out/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        run(out)
        rc=0
    except Exception:traceback.print_exc()
    finally:app.close(exit_code=rc)
    raise SystemExit(rc)
