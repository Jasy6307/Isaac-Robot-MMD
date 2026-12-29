"""Frozen controller comparison on the unchanged U3dance_v2 four-clip benchmark."""
import json
import os
import sys
import traceback
from pathlib import Path

repo=Path(__file__).resolve().parents[2]
root=repo/'output/mimicnow_h1'
refs=root/'U3dance_v2'
version=sys.argv[1]
assert version in ('U43','U42','U3')
out=root/'U43dance'/version
out.mkdir(parents=True,exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def save(p,value):
    p.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')


def run():
    import torch
    import numpy as np
    from scipy.spatial.transform import Rotation
    from src.motion_library import digest
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.u43 import U43
    from src.u42 import U42
    from src.u3 import U3
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    cp=root/version/{'U43':'U4.3.pt','U42':'U4.2.pt','U3':'U3.pt'}[version]
    sha=digest(cp)
    frozen=read(root/'U43/freeze.json')
    history=read(root/'U3dance_eval/result.json')
    assert sha=={'U43':frozen['sha256'],'U42':frozen['seed_actor_sha256'],'U3':history['sha256']}[version]
    assert history['sha256']=='7771f9705bc111c306f478f658617d6692ee3512a54418ab0a499384645202e8'
    for file,h in frozen['inference_files'].items():
        assert digest(repo/file)==h
    mf=refs/'manifest.json'
    assert digest(mf)=='31e9b136dcfe4f1008819341be718f06f4caeb0bd3f3d8e29b455e9644a26e09'
    bank=read(mf)
    keys=list(bank)
    assert keys==['D01','D02','D03','D04']
    assert [bank[k]['start'] for k in keys]==[59,45,310,30]
    modes={'main':keys,'reverse':keys[::-1],'clear':keys}
    plan=dict(version=version,checkpoint=str(cp),sha256=sha,manifest=digest(mf),script=digest(Path(__file__)),
              motion_hashes={k:bank[k]['hash'] for k in keys},modes=modes,physics_hz=120,control_hz=30,
              min_height=.70,active_steps=120,hold_steps=60)
    save(out/'plan.json',plan)
    net={'U43':U43,'U42':U42,'U3':U3}[version](cp,'cuda:0')
    frames=[]

    class Recorded(H1PhysX):
        def step(self,*args,**kwargs):
            assert kwargs['min_height']==.70
            t=super().step(*args,**kwargs)
            pose=self.robot.get_link_transforms()[0].clone()
            pose[:,:3]-=self.origins[0]
            frames.append(pose)
            return t

    e=Recorded(1)
    for mode,order in modes.items():
        dest=out/mode
        dest.mkdir()
        report={}
        frames.clear()
        for k in order:
            m=bank[k]
            f=refs/(k+'.npz')
            assert digest(f)==history['metrics'][k]['ref_hash']==m['hash']
            with np.load(f) as data:
                x=data['x']
            assert x.shape==(181,80) and np.isfinite(x).all()
            r=torch.tensor(x,device=e.device)
            quat=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
            e.initial[0]=torch.tensor(np.r_[x[0,:3],quat,x[0,12:]],device=e.device)
            start=len(frames)
            if mode=='clear':
                # Outside the clip only. Restore all 75 state components before testing.
                tmp=e.initial.clone()
                tmp[:,2]+=1.
                e.reset(states=tmp)
                t=e.step(r[0:1,18:49]/e.scale,min_height=.70)
                assert float(t['contact'].abs().max())<1.e-6
                frames.pop()
            path=dest/(k+'.pt')
            evaluate(e,net.bind(r,e.frame),r,3,path)
            tr=torch.load(path,weights_only=True,map_location='cpu')
            s0=tr['s'][0].clone()
            if (s0[0,3:7]*e.initial[0,3:7].cpu()).sum()<0:
                s0[:,3:7]*=-1
            assert torch.allclose(s0,e.initial.cpu(),atol=1.e-5)
            s=tr['s1'][:,0].numpy()
            n=len(s)
            assert n==len(frames)-start and np.isfinite(s).all()
            d=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=-1)
            err=np.rad2deg(abs(s[:,13:44]-x[1:n+1,18:49]))
            q=float(err.mean())
            term=bool(tr['term'].any())
            assert term or n==180
            fail=[]
            if term or n!=180:fail.append('termination')
            if q>10 or d.mean()>.15 or np.quantile(d,.95)>.30:fail.append('tracking')
            speed=None if term else float(np.linalg.norm(s[-60:,7:9],axis=-1).mean())
            if speed is not None and (speed>.05 or d[-1]>.05):fail.append('finish')
            report[k]=dict(name=m['name'],label=k,start=start,steps=n,planned=180,terminated=term,
                active_steps=120,active_done=n>120 or (n==120 and not term),
                q_deg=q,xy_m=float(d.mean()),p95_m=float(np.quantile(d,.95)),last_z=float(s[-1,2]),
                active_q_deg=float(err[:120].mean()),active_xy_m=float(d[:120].mean()),
                last_xy_m=float(d[-1]),hold_mps=speed,passed=not fail,fail=fail,ref_hash=m['hash'],
                mobile=bool(getattr(net,'mix',True)),trace=digest(path))
            print('TEST',version,mode,k,n,round(q,2),round(100*float(d.mean()),2),fail,flush=True)
            save(dest/'progress.json',report)
        assert digest(cp)==sha
        poses=torch.stack(frames).cpu().numpy()
        assert np.isfinite(poses).all()
        np.savez(dest/'actual.npz',poses=poses,names=e.links)
        save(dest/'result.json',dict(**plan,mode=mode,metrics=report,poses=digest(dest/'actual.npz')))
        print('DONE',version,mode,sum(m['passed'] for m in report.values()),
              'dance',sum(min(m['steps'],120) for m in report.values()),'total',len(frames),flush=True)


code=1
try:
    run()
    code=0
except BaseException:
    traceback.print_exc()
finally:
    app.close(exit_code=code)
