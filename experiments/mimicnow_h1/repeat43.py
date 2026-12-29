"""Check D01 repeatability after three known lead-ins, without reopening any holdouts."""
from pathlib import Path
import json
import os
import sys
import traceback

root = Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
assert sys.argv[1].isidentifier() and sys.argv[1].startswith('U43repeat')
out = root/sys.argv[1]
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(name, data):
    (out/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


def run():
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.motion_library import digest
    from src.u42 import U42
    from src.u43 import U43

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    ev=root/'U43eval'
    frozen=read(root/'U43/freeze.json')
    original=read(ev/'result.json')
    old=read(ev/'baseline.json')
    assert digest(Path(original['checkpoint']))==frozen['sha256']==original['sha256']
    assert digest(Path(old['checkpoint']))==frozen['seed_actor_sha256']==old['sha256']
    for file,h in frozen['inference_files'].items():
        assert digest(root.parents[1]/file)==h
    policies={'U43':U43(Path(original['checkpoint']),'cuda:0'),'U42':U42(Path(old['checkpoint']),'cuda:0')}
    sequences=[('S15','E05','A17'),('A17','E05','S15')]
    order=[(lead,key) for block,leads in enumerate(sequences) for lead in leads
           for key in (('U42','U43') if not block else ('U43','U42'))]
    plan=dict(actor=original['sha256'],previous=old['sha256'],lead='U43',D01=order,script=digest(Path(__file__)),
              initial=dict(current=digest(ev/'result.json'),previous=digest(ev/'baseline.json')))
    save('plan.json',plan)

    historical=root/'U42eval/D01.pt'
    formal=ev/'baseline/D01.pt'
    earlier=read(root/'U42eval/result.json')
    assert earlier['sha256']==old['sha256']
    assert earlier['metrics']['D01']['ref_hash']==old['metrics']['D01']['ref_hash']
    def trace(p):
        return torch.load(p,map_location='cpu',weights_only=True)
    first,second=trace(historical),trace(formal)
    assert torch.equal(first['s'][0],second['s'][0]) and torch.equal(first['target'][0],second['target'][0])
    def vertical(t):
        return t['contact'][0,0,0,:,2].tolist()
    comparison=dict(old=digest(historical),new=digest(formal),old_forces=vertical(first),new_forces=vertical(second))
    save('first_step.json',comparison)
    expected={k:trace(ev/file) for k,file in [('U42','baseline/D01.pt'),('U43','D01.pt')]}
    class Trial(H1PhysX):
        def step(self,*args,**kwargs):
            self.counter+=1
            kwargs['min_height']=min(.70,float(self.x[self.counter,2])-.20)
            return super().step(*args,**kwargs)
    env=Trial(1)
    results=[]

    def test(clip,actor,lead):
        m=original['metrics'][clip]
        path=root/('U43extra' if clip=='A17' else 'U43dev')/(clip+'.npz')
        assert digest(path)==m['ref_hash']==old['metrics'][clip]['ref_hash']
        with np.load(path) as d:
            x=d['x']
        env.x=x
        env.counter=0
        ref=torch.tensor(x,device=env.device)
        q0=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
        env.initial[0]=torch.tensor(np.r_[x[0,:3],q0,x[0,12:]],device=env.device)
        dst=out/f'{len(results):02d}_{actor}_{clip}.pt'
        evaluate(env,policies[actor].bind(ref,env.frame),ref,3,dst)
        t=trace(dst)
        s=t['s1'][:,0].numpy()
        n=len(s)
        assert np.isfinite(s).all() and n==env.counter
        halted=bool(t['term'].any())
        assert halted or n==m['planned']
        xy=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=1)
        q=np.rad2deg(np.abs(s[:,13:44]-x[1:n+1,18:49]))
        speed=None if halted else float(np.mean(np.linalg.norm(s[-60:,7:9],axis=1)))
        passed=not halted and q.mean()<=10 and xy.mean()<=.15 and np.quantile(xy,.95)<=.30 and xy[-1]<=.05 and speed<=.05
        row=dict(key=clip,actor=actor,after=lead,passed=bool(passed),steps=n,terminated=halted,
                 xy_m=float(xy.mean()),end_xy_m=float(xy[-1]),hold_mps=speed,first_substep_N=vertical(t),
                 trace=dst.name,sha256=digest(dst),ref_sha256=m['ref_hash'])
        if clip=='D01':
            source=expected[actor]
            assert torch.equal(t['s'][0],source['s'][0])
            assert torch.allclose(t['target'][0],source['target'][0],atol=1.e-6,rtol=0)
            b=min(n,len(source['s1']))
            row['max_xy_change_vs_official_m']=float((t['s1'][:b,0,:2]-source['s1'][:b,0,:2]).norm(dim=1).max())
        results.append(row)
        print(len(results),clip,actor,lead,n,bool(passed),round(float(xy[-1]),4),flush=True)
        save('progress.json',results)
    for lead,key in order:
        test(lead,'U43',None)
        test('D01',key,lead)
    assert all(digest(ev/f)==plan['initial'][k] for k,f in [('current','result.json'),('previous','baseline.json')])
    assert digest(Path(original['checkpoint']))==plan['actor'] and digest(Path(old['checkpoint']))==plan['previous']
    save('result.json',dict(plan=plan,history=comparison,rows=results))


code=1
try:
    run()
    code=0
except BaseException:
    traceback.print_exc()
finally:
    app.close(exit_code=code)
