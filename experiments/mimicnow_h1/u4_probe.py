"""Short open-loop PhysX probes, independent of the frozen U3 policy."""
from pathlib import Path
import sys,json,os,traceback
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
out=root/sys.argv[1]
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
def run():
    import numpy as np,torch
    from scipy.spatial.transform import Rotation
    from src.motion_library import MotionLibrary,digest
    from src.physx_env import H1PhysX
    torch.set_num_threads(2)
    folder=root/(sys.argv[2] if len(sys.argv)>2 else 'U4refs')
    db=MotionLibrary(folder/'library')
    keys=list(db.clips)
    e=H1PhysX(len(keys))
    items={k:[] for k in keys}
    for ratio in (0,.25,.5,.75,1.):
        starts=[round(ratio*(db.clips[k]['active_steps']-9)) for k in keys]
        x=np.stack([db.get(k)[0][j:j+10] for k,j in zip(keys,starts)])
        quat=Rotation.from_matrix(x[:,0,3:12].reshape(-1,3,3)).as_quat()[:,[3,0,1,2]]
        init=np.column_stack([x[:,0,:3],quat,x[:,0,12:]])
        e.reset(states=torch.tensor(init,dtype=torch.float32,device=e.device))
        trials=[]
        for i in range(1,10):
            r=torch.tensor(x[:,i],device=e.device)
            tr=e.step((r[:,18:49]+.04*r[:,49:])/e.scale,min_height=0.)
            assert torch.isfinite(tr['s1']).all()
            trials.append(torch.stack(((tr['s1'][:,:3]-r[:,:3]).norm(dim=-1),
                (tr['s1'][:,13:44]-r[:,18:49]).abs().mean(-1).rad2deg(),
                (tr['pd_ratio'].abs()>1).float().mean((1,2)),tr['contact'][...,2].mean(1).sum(1)),1))
        stats=torch.stack(trials).cpu().numpy()
        for j,k in enumerate(keys):
            items[k].append(dict(start=starts[j],max_root_m=float(stats[:,j,0].max()),
                mae_deg=float(stats[:,j,1].mean()),pd_fraction=float(stats[:,j,2].mean()),
                peak_load_N=float(stats[:,j,3].max())))
    (out/'checks.json').write_text(json.dumps(dict(manifest=digest(folder/'manifest.json'),items=items),indent=2,allow_nan=False))
    print('PROBES',len(keys)*5,'ok')
code=1
try:
    run()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
