"""Post-freeze contact history diagnostic for E05 only. Keep original scores unchanged."""
import json
import os
from pathlib import Path
import sys
import traceback
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
assert sys.argv[1].startswith('U43order') and sys.argv[1].isidentifier()
out=root/sys.argv[1]
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def write(name,x):
    (out/name).write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')


def run():
    import torch
    import numpy as np
    from scipy.spatial.transform import Rotation
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.motion_library import digest
    from src.u43 import U43
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    score=root/'U43eval/result.json'
    old=read(score)
    freeze=read(root/'U43/freeze.json')
    assert freeze['sha256']==old['sha256']==digest(Path(old['checkpoint']))
    for file,signature in freeze['inference_files'].items():
        assert digest(root.parents[1]/file)==signature
    prior=torch.load(root/'U43eval/E05.pt',weights_only=True,map_location='cpu')
    assert old['metrics']['E05']['passed']
    recorded=root/'U43eval/E05.npz'
    def command_hash():
        return dict(official=digest(score),left=digest(recorded),checkpoint=old['checkpoint'],sha256=digest(Path(old['checkpoint'])),
                    script=digest(Path(__file__)))
    initial=command_hash()
    schedule=[(None,False)]
    for run in range(2):
        for item in (['D01','E04','S15'] if run==0 else ['S15','E04','D01']):
            for clear in ([False,True] if run==0 else [True,False]):
                schedule.append((item,clear))
    write('plan.json',dict(**initial,schedule=schedule))
    frames=[]
    class Trial(H1PhysX):
        def step(self,*args,**kwargs):
            kwargs['min_height']=min(.70,float(self.x[len(frames)+1,2])-.20)
            t=super().step(*args,**kwargs)
            pose=self.robot.get_link_transforms()[0].clone()
            pose[:,:3]-=self.origins[0]
            frames.append(pose)
            return t
    policy=U43(Path(old['checkpoint']),'cuda:0')
    env=Trial(1)
    def execute(key,file,clear=False):
        f=root/'U43dev'/(key+'.npz')
        assert digest(f)==old['metrics'][key]['ref_hash']
        with np.load(f) as a:
            x=a['x']
        env.x=x
        r=torch.tensor(x,device=env.device)
        q=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
        env.initial[0]=torch.tensor(np.r_[x[0,:3],q,x[0,12:]],device=env.device)
        frames.clear()
        if clear:
            # Only the intervening step is elevated. Reset the exact original state afterwards.
            tmp=env.initial.clone()
            tmp[:,2]+=1.
            env.reset(states=tmp)
            t=env.step(r[0:1,18:49]/env.scale)
            assert float(t['contact'].abs().max())<1.e-6
            frames.clear()
        evaluate(env,policy.bind(r,env.frame),r,3,out/(file+'.pt'))
        tr=torch.load(out/(file+'.pt'),weights_only=True,map_location='cpu')
        n=len(tr['s1'])
        assert len(frames)==n and torch.isfinite(tr['s1']).all()
        if key!='E05':
            return n
        assert torch.equal(tr['s'][0],prior['s'][0])
        assert torch.allclose(tr['target'][0],prior['target'][0],rtol=0.,atol=1.e-6)
        np.savez(out/(file+'.npz'),poses=torch.stack(frames).cpu().numpy(),names=env.links)
        s=tr['s1'][:,0].numpy()
        d=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=1)
        q=np.rad2deg(np.abs(s[:,13:44]-x[1:n+1,18:49]))
        term=bool(tr['term'].any())
        assert term or n==len(x)-1
        v=None if term else float(np.linalg.norm(s[-60:,7:9],axis=1).mean())
        passed=not term and q.mean()<=10 and d.mean()<=.15 and np.quantile(d,.95)<=.30 and d[-1]<=.05 and v<=.05
        return dict(label=file,ref_hash=old['metrics'][key]['ref_hash'],steps=n,planned=len(x)-1,active_steps=len(x)-61,
                    passed=bool(passed),terminated=term,first_N=tr['contact'][0,0,0,:,2].tolist(),
                    initial_state_max=float((tr['s'][0]-prior['s'][0]).abs().max()),
                    first_command_max=float((tr['target'][0]-prior['target'][0]).abs().max()),
                    mean_q_deg=float(q.mean()),xy_m=float(d.mean()),p95_m=float(np.quantile(d,.95)),
                    hold_mps=v,last_xy_m=float(d[-1]),trace=digest(out/(file+'.pt')),poses=digest(out/(file+'.npz')))
    metrics={}
    start=0
    for i,(lead,clear) in enumerate(schedule):
        lead_steps=execute(lead,f'lead_{i:02d}_{lead}') if lead else 0
        label=f'E05-{i:02d}'
        rec=execute('E05',label,clear)
        name=lead+(' 后 · 先脱离接触' if clear else ' 后 · 直接重置') if lead else '初次启动'
        rec.update(lead=lead,lead_steps=lead_steps,clear=clear,video_start=start,name=name,video='Anon_H1_U43_order.mp4')
        metrics[label]=rec
        start+=rec['planned']
        print(label,lead,clear,lead_steps,rec['steps'],rec['passed'],round(rec['first_N'][1],3),flush=True)
        write('progress.json',metrics)
    assert command_hash()==initial
    write('result.json',dict(**initial,metrics=metrics,frames=start))


code=1
try:
    run()
    code=0
except BaseException:
    traceback.print_exc()
finally:
    app.close(exit_code=code)
