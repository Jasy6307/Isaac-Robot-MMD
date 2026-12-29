"""One frozen actor, original U4.0 thresholds, independent per-motion PhysX trials."""
from pathlib import Path
import json,os,sys,traceback
repo=Path(__file__).resolve().parents[2]
root=repo/'output/mimicnow_h1'
out=root/sys.argv[1]
assert sys.argv[1].isidentifier()
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')

def run():
    import numpy as np,torch
    from scipy.spatial.transform import Rotation
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.u42 import U42,foot_diagnostics
    from src.u43 import U43
    from src.motion_library import geometry
    from src.motion_library import digest,MotionLibrary
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    frozen=read(root/'U43/freeze.json')
    cp=root/'U43/U4.3.pt'
    oldcp=root/'U42/U4.2.pt'
    oldrun=root/'U42eval'
    oldresult=read(oldrun/'result.json')
    dev=root/frozen['refs_folder']
    new=root/'U43blind'
    assert digest(cp)==frozen['sha256'] and digest(oldcp)==oldresult['sha256']
    for file,h in frozen['inference_files'].items():assert digest(repo/file)==h
    assert digest(dev/'manifest.json')==frozen['manifest']
    assert digest(new/'manifest.json')==frozen['blind_sha256']
    assert digest(new/'seal.json')==frozen['seal_sha256']
    extra=root/'U43extra'
    assert digest(extra/'manifest.json')==frozen['extra']
    assert digest(Path(__file__))==frozen['script']
    for p,h in frozen['split'].items():assert digest(root/'U43split'/p)==h
    for f in (dev,extra,new):
        assert digest(f/'library/library.json')==read(f/'seal.json')['library']
    libraries={f:MotionLibrary(f/'library') for f in (dev,new,extra)}
    metas={f:read(f/'manifest.json') for f in libraries}
    raw=[v['original']['sha256'] for f in (dev,new,extra) for v in metas[f].values()]
    assert len(set(raw))==len(raw)==91 and len(metas[dev])==54 and len(metas[new])==16
    assert set(metas[dev])==set(oldresult['metrics'])
    assert all(not v['qa']['warnings'] for v in metas[dev].values())
    edited=[k for k,m in metas[dev].items() if m['ref_hash']!=oldresult['metrics'][k]['ref_hash']]
    assert set(edited)=={'E01','E02','E03','E04','E05','E06','P03','P04','P05'}
    net=U43(cp,'cuda:0')
    frames=[]
    class Recorded(H1PhysX):
        def step(self,*args,**kw):
            kw['min_height']=min(.70,float(self.ref[len(frames)+1,2])-.20)
            t=super().step(*args,**kw)
            pose=self.robot.get_link_transforms()[0].clone()
            pose[:,:3]-=self.origins[0]
            frames.append(pose)
            return t
    e=Recorded(1)

    def trial(folder,k,policy,dest,tag,start):
        m=metas[folder][k]
        f=folder/(k+'.npz')
        assert digest(f)==m['ref_hash']
        x=libraries[folder].get(k)[0]
        e.ref=x
        assert np.array_equal(np.load(f)['x'],x)
        r=torch.tensor(x,device=e.device)
        quat=Rotation.from_matrix(x[0,3:12].reshape(3,3)).as_quat()[[3,0,1,2]]
        e.initial[0]=torch.tensor(np.r_[x[0,:3],quat,x[0,12:]],device=e.device)
        path=dest/(k+'.pt')
        frames.clear()
        evaluate(e,policy.bind(r,e.frame),r,3,path)
        tr=torch.load(path,weights_only=True,map_location='cpu')
        s0=tr['s'][0].clone()
        if (s0[0,3:7]*e.initial[0,3:7].cpu()).sum()<0:s0[:,3:7]*=-1
        assert torch.allclose(s0,e.initial.cpu(),atol=1.e-5)
        s=tr['s1'][:,0].numpy()
        n=len(s)
        assert len(frames)==n and np.isfinite(s).all()
        poses=torch.stack(frames).cpu().numpy()
        assert np.isfinite(poses).all()
        np.savez(dest/(k+'.npz'),poses=poses,names=e.links)
        d=np.linalg.norm(s[:,:2]-x[1:n+1,:2],axis=-1)
        err=np.rad2deg(abs(s[:,13:44]-x[1:n+1,18:49]))
        q=float(err.mean())
        terminated=bool(tr['term'].any())
        fail=[]
        if terminated or n!=len(x)-1:fail.append('termination')
        if q>10 or d.mean()>.15 or np.quantile(d,.95)>.30:fail.append('tracking')
        speed=None if terminated else float(np.linalg.norm(s[-60:,7:9],axis=-1).mean())
        if speed is not None and (speed>.05 or d[-1]>.05):fail.append('finish')
        a=m['steps']
        # Additional diagnostics, without moving the U4.0 goalposts.
        incline=np.rad2deg(np.arccos((1-2*(s[:,4]**2+s[:,5]**2)).clip(-1,1)))
        sole=tr['sole'][:,0].numpy()
        force=tr['contact'][:,0,:,:,2].mean(1).numpy()
        mask=(force[1:]>5)&(force[:-1]>5)
        speedfoot=np.linalg.norm(np.diff(sole[...,:2],axis=0),axis=-1).mean(-1)*30
        z=float(s[-1,2])
        print('TRIAL',tag,k,n,len(x)-1,round(q,2),round(float(d.mean()),3),fail,flush=True)
        foot=foot_diagnostics(tr,x,geometry(x)[2])
        return dict(**foot,name=m['name'],label=k,steps=n,planned=len(x)-1,active_steps=a,
            completed_active=n>a or (n==a and not terminated),terminated=terminated,
            q_deg=q,xy_m=float(d.mean()),p95_m=float(np.quantile(d,.95)),last_z=z,
            active_q_deg=float(err[:a].mean()),active_xy_m=float(d[:a].mean()),min_z=float(s[:,2].min()),
            sub70=int((s[:,2]<.70).sum()),hold_mps=speed,passed=not fail,fail=fail,ref_hash=m['ref_hash'],
            mobile=True,flip=False,video_start=start,video='Anon_H1_U43_'+tag+'.mp4' if tag in ('dev','new','extra') else None,
            last_xy_m=float(d[-1]),peak_tilt_deg=float(incline.max()),last_tilt_deg=float(incline[-1]),
            no_support=int((force.max(1)<5).sum()),contact_speed_mps=float(speedfoot[mask].mean()) if mask.any() else None)

    def group(folder,keys,policy,dest,tag):
        dest.mkdir(exist_ok=True)
        records={}
        start=0
        for k in keys:
            records[k]=trial(folder,k,policy,dest,tag,start)
            start+=records[k]['planned']
            write(dest/(tag+'_progress.json'),records)
        print('GROUP',tag,sum(v['passed'] for v in records.values()),'/',len(records),flush=True)
        return records
    keys=sorted(metas[dev],key=lambda k:('CSDNEP'.index(k[0]),k))
    res=group(dev,keys,net,out,'dev')
    assert digest(cp)==frozen['sha256']
    res.update(group(new,sorted(metas[new]),net,out,'new'))
    assert digest(cp)==frozen['sha256']
    res.update(group(extra,sorted(metas[extra]),net,out,'extra'))
    assert digest(cp)==frozen['sha256']
    def publish(file,ckpt,records):
        write(out/file,dict(checkpoint=str(ckpt),sha256=digest(ckpt),refs_folder=dev.name,refs_sha256=frozen['manifest'],
              blind_sha256=frozen['blind_sha256'],extra_sha256=frozen['extra'],metrics=records))
    publish('result.json',cp,res)
    # Rerun every baseline from identical initialization and inputs, including the 45 unchanged clips.
    old=U42(oldcp,'cuda:0')
    base=group(dev,keys,old,out/'baseline','previous')
    base.update(group(new,sorted(metas[new]),old,out/'baseline','holdout'))
    base.update(group(extra,sorted(metas[extra]),old,out/'baseline','training'))
    assert digest(oldcp)==oldresult['sha256'] and digest(cp)==frozen['sha256']
    assert all(base[k]['ref_hash']==res[k]['ref_hash'] for k in res)
    publish('baseline.json',oldcp,{k:base[k] for k in res})
    for tag,data in [('U42',base),('U43',res)]:
        print(tag,'DEV/NEW/EXTRA',sum(data[k]['passed'] for k in keys),sum(data[k]['passed'] for k in metas[new]),sum(data[k]['passed'] for k in metas[extra]))
code=1
try:
    run()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
