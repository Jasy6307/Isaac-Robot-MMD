"""Frozen U3 four source-dance trials. No reset inside a trial."""
import os,sys,json,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
out=root/sys.argv[1]
refs=root/'U3dance_v2'
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
def run():
    import numpy as np,torch
    from scipy.spatial.transform import Rotation
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.u3 import U3
    from src.motion_library import digest
    torch.set_num_threads(2)
    cp=root/'U3/U3.pt'
    sha=digest(cp)
    assert sha=='7771f9705bc111c306f478f658617d6692ee3512a54418ab0a499384645202e8'
    net=U3(cp,'cuda:0')
    frames=[]
    class Recorded(H1PhysX):
        def step(self,*args,**kwargs):
            result=super().step(*args,**kwargs)
            pose=self.robot.get_link_transforms()[0].clone()
            pose[:,:3]-=self.origins[0]
            frames.append(pose)
            return result
    e=Recorded(1)
    report={}
    for key,m in json.loads((refs/'manifest.json').read_text(encoding='utf8')).items():
        path=refs/(key+'.npz')
        assert digest(path)==m['hash']
        data=np.load(path)
        x=data['x']
        r=torch.tensor(x,device=e.device)
        quat=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
        e.initial[0]=torch.tensor(np.r_[x[0,:3],quat,x[0,12:]],device=e.device)
        path=out/(key+'.pt')
        start=len(frames)
        evaluate(e,net.bind(r,e.frame),r,3,path)
        tr=torch.load(path,weights_only=True,map_location='cpu')
        s=tr['s1'][:,0].numpy()
        n=len(s)
        assert n==len(frames)-start and np.isfinite(s).all()
        d=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=-1)
        q=float(np.rad2deg(abs(s[:,13:44]-x[1:n+1,18:49])).mean())
        terminated=bool(tr['term'].any())
        fail=[]
        if terminated or n!=180:fail.append('termination')
        if q>10 or d.mean()>.15 or np.quantile(d,.95)>.30:fail.append('tracking')
        speed=None if terminated else float(np.linalg.norm(s[-60:,7:9],axis=-1).mean())
        if speed is not None and (speed>.05 or d[-1]>.05):fail.append('finish')
        report[key]=dict(name=m['name'],label=key,start=start,steps=n,planned=180,terminated=terminated,
            q_deg=q,xy_m=float(d.mean()),p95_m=float(np.quantile(d,.95)),last_z=float(s[-1,2]),
            hold_mps=speed,passed=not fail,fail=fail,ref_hash=m['hash'],mobile=bool(net.mix))
        print(key,report[key],flush=True)
    assert digest(cp)==sha
    np.savez(out/'actual.npz',poses=torch.stack(frames).cpu().numpy(),names=e.links)
    (out/'result.json').write_text(json.dumps(dict(sha256=sha,checkpoint=str(cp),metrics=report),ensure_ascii=False,indent=2),encoding='utf8')
code=1
try:
    run()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
