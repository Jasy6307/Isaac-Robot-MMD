"""Select a mirrored gain correction by exact single-instance development trials."""
from pathlib import Path
import json,os,traceback
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
out=root/'U2c'
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def select():
    import torch
    from src.u2 import U2,features,basis
    from src.motion_library import MotionLibrary,digest
    from src.mobility_checks import score
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    env=H1PhysX(1)
    base=root/'U2b/U2.pt'
    lib=MotionLibrary(root/'U1_holdout_v1/library')
    key='G05'
    ref=torch.tensor(lib.get(key)[0],device=env.device)
    net=U2(base,env.device)
    cp=torch.load(base,weights_only=True,map_location='cpu')
    x=features(net.mirror('reference',ref))
    phi=basis(x,net.centers)
    raw=(phi@net.weights)[:32]
    params=torch.load(base.parent/'G05.pt',weights_only=True,map_location='cpu')
    for i,p in enumerate(params[1:],1):
        net.adjust[1,phi.argmax()]=p.double()-raw
        path=out/f'test{i}.pt'
        evaluate(env,net.bind(ref,env.frame),ref,3,path)
        result=score(key,torch.load(path,weights_only=True,map_location='cpu'),lib,family='M1')
        print('G05',i,result['steps'],result['fail'],flush=True)
        with (out/'search.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        if result['passed']:
            cp['adjust']=net.adjust
            torch.save(cp,out/'U2.pt')
            (out/'train.json').write_text(json.dumps(dict(base=digest(base),index=i,sha256=digest(out/'U2.pt'))))
            return
    raise RuntimeError('No candidate passed')
code=1
try:
    select()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
