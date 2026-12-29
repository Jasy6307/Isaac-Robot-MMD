"""Frozen U3 test on the locked U4.0 source list; no training, restarts, or state forcing."""
import os,sys,traceback,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
out=root/sys.argv[1]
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
    from src.motion_library import digest,MotionLibrary
    torch.set_num_threads(2)
    rootref=root/'U4refs'
    manifest=rootref/'manifest.json'
    sha=digest(manifest)
    assert sha==json.loads((root/'U4probe/checks.json').read_text())['manifest']
    bank=json.loads(manifest.read_text(encoding='utf8'))
    lib=MotionLibrary(rootref/'library')
    assert len(bank)==30 and list(bank)==list(lib.clips)
    cp=root/'U3/U3.pt'
    model=digest(cp)
    assert model=='7771f9705bc111c306f478f658617d6692ee3512a54418ab0a499384645202e8'
    net=U3(cp,'cuda:0')
    frames=[]
    class Recorded(H1PhysX):
        def step(self,*args,**kw):
            # Low squats can legitimately be lower than the old 0.70 m floor.
            kw['min_height']=min(.70,float(x[len(frames)+1,2])-.20)
            t=super().step(*args,**kw)
            pose=self.robot.get_link_transforms()[0].clone()
            pose[:,:3]-=self.origins[0]
            frames.append(pose)
            return t
    e=Recorded(1)
    report={}
    video={'C':0,'S':0}
    for k,m in bank.items():
        f=rootref/(k+'.npz')
        assert digest(f)==m['ref_hash']
        x=lib.get(k)[0]
        assert np.array_equal(np.load(f)['x'],x)
        r=torch.tensor(x,device=e.device)
        quat=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
        e.initial[0]=torch.tensor(np.r_[x[0,:3],quat,x[0,12:]],device=e.device)
        path=out/(k+'.pt')
        frames.clear()
        evaluate(e,net.bind(r,e.frame),r,3,path)
        tr=torch.load(path,weights_only=True,map_location='cpu')
        s=tr['s1'][:,0].numpy()
        n=len(s)
        assert len(frames)==n and np.isfinite(s).all()
        poses=torch.stack(frames).cpu().numpy()
        assert np.isfinite(poses).all()
        np.savez(out/(k+'.npz'),poses=poses,names=e.links)
        d=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=-1)
        err=np.rad2deg(abs(s[:,13:44]-x[1:n+1,18:49]))
        q=float(err.mean())
        terminated=bool(tr['term'].any())
        fail=[]
        if terminated or n!=len(x)-1:fail.append('termination')
        if q>10 or d.mean()>.15 or np.quantile(d,.95)>.30:fail.append('tracking')
        speed=None if terminated else float(np.linalg.norm(s[-60:,7:9],axis=-1).mean())
        if speed is not None and (speed>.05 or d[-1]>.05):fail.append('finish')
        group=k[0]
        a=m['steps']
        report[k]=dict(name=m['name'],label=k,steps=n,planned=len(x)-1,active_steps=a,
            completed_active=n>a or (n==a and not terminated),terminated=terminated,
            q_deg=q,xy_m=float(d.mean()),p95_m=float(np.quantile(d,.95)),last_z=float(s[-1,2]),
            active_q_deg=float(err[:a].mean()),active_xy_m=float(d[:a].mean()),min_z=float(s[:,2].min()),
            sub70=int((s[:,2]<.70).sum()),hold_mps=speed,passed=not fail,fail=fail,ref_hash=m['ref_hash'],
            mobile=bool(net.mix),flip=bool(net.flip),video_start=video[group],
            video='Anon_H1_U4_'+('CMU' if group=='C' else '100STYLE')+'.mp4')
        video[group]+=len(x)-1
        print('RESULT',k,n,len(x)-1,round(q,2),round(float(d.mean()),3),fail,flush=True)
        (out/'progress.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    assert digest(cp)==model and digest(manifest)==sha
    (out/'result.json').write_text(json.dumps(dict(checkpoint=str(cp),sha256=model,refs_sha256=sha,
        metrics=report),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
code=1
try:
    run()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
