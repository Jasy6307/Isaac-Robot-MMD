"""Select a mirrored gain correction by exact single-instance development trials."""
from pathlib import Path
import json,os,traceback
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
import sys
run,kind=sys.argv[1:3]
assert run.isidentifier() and kind in ('hold0','hold1','knee0','knee1')
out=root/(run+'_'+kind)
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def select():
    import torch
    from src.u3 import U3
    from src.motion_library import MotionLibrary,digest
    from src.mobility_checks import score
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    env=H1PhysX(1)
    base=root/'U2c/U2.pt'
    lib=MotionLibrary(root/'U3_train/library')
    bank=root/run/(kind+'.pt')
    if not bank.exists():bank=root/run/(kind[:-1]+'.pt')
    params,fb=torch.load(bank,weights_only=True,map_location='cpu')
    cp=torch.load(base,weights_only=True,map_location='cpu')
    cp['timing']={}
    torch.save(cp,out/'init.pt')
    net=U3(out/'init.pt',env.device)
    tests=[3,2,4,1] if kind.startswith('hold') else [11,10,12,9]
    tests=[i+4*int(kind[-1]) for i in tests]
    for i,p in enumerate(params[:16]):
        net.timing[kind]=(p,fb)
        failed=[]
        for j in tests:
            key=f'R{j:02}'
            ref=torch.tensor(lib.get(key)[0],device=env.device)
            path=out/f'{key}_{i}.pt'
            evaluate(env,net.bind(ref,env.frame),ref,3,path)
            result=score(key,torch.load(path,weights_only=True,map_location='cpu'),lib,family=lib.clips[key]['family'])
            print(kind,i,key,result['steps'],result['fail'],flush=True)
            with (out/'search.jsonl').open('a') as f:f.write(json.dumps(dict(index=i,key=key,**result))+'\n')
            if not result['passed']:
                failed.append(j)
                break
        if not failed:
            (out/'selected.json').write_text(json.dumps(dict(index=i)))
            return
        tests.remove(j)
        tests.insert(0,j)
    raise RuntimeError('no shared candidate')
code=1
try:
    select()
    code=0
except BaseException:traceback.print_exc()
finally:app.close(exit_code=code)
