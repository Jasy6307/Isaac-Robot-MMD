"""Screen elite candidates with the unmodified H1 single-body trace and M gates."""
from pathlib import Path
import argparse,os,traceback,json,shutil
BASE=Path(__file__).resolve().parent
RUNS=BASE.parents[1]/'output/mimicnow_h1'
p=argparse.ArgumentParser()
p.add_argument('--train',required=True)
p.add_argument('--run',required=True)
p.add_argument('--limit',type=int,default=20)
args=p.parse_args()
if not args.train.isidentifier() or not args.run.isidentifier():p.error('invalid name')
src=RUNS/args.train
out=RUNS/args.run
out.mkdir(exist_ok=False)
(out/'pid.txt').write_text(str(os.getpid()))
from isaaclab.app import AppLauncher
app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app

def run():
    import torch,numpy as np
    from src.physx_env import H1PhysX
    from src.fusion_io import load_fusion
    from src.d20_loop import Policy
    from src.support import action
    from src.motion_library import MotionLibrary,digest
    from src.mobility_checks import score
    from src.lower_validation import evaluate
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    lib=MotionLibrary(RUNS/'stage_d_m01/library')
    poses=[]
    class Capture(H1PhysX):
        def step(self,*a,**kw):
            tr=super().step(*a,**kw)
            pos=self.robot.get_link_transforms()[0].clone()
            pos[:,:3]-=self.origins[0]
            poses.append(pos)
            return tr
    e=Capture(1)
    actor=Policy(load_fusion(RUNS/'fusion_v1/F1.pt',e.device)).to(e.device).eval()
    candidates=[]
    for path in src.glob('elite_*.pt'):
        ck=torch.load(path,weights_only=True,map_location='cpu')
        for i,c in enumerate(ck['cost']):
            candidates.append((float(c),path,i))
    if not candidates:raise RuntimeError('No completed elite checkpoint')
    best=None
    for cost,path,i in sorted(candidates)[:args.limit]:
        ck=torch.load(path,weights_only=True,map_location=e.device)
        key=ck['clip']
        params=ck['params'][i:i+1]
        actor.feedback.load_state_dict(ck['feedback'])
        x,_=lib.get(key)
        ref=torch.tensor(x,device=e.device)
        def act(s,r):
            return action(actor,s,r,ref[(e.frame+7).clamp_max(len(ref)-1)],params)
        poses.clear()
        scratch=out/'trial.pt'
        evaluate(e,act,ref,3,scratch)
        trace=torch.load(scratch,weights_only=True,map_location='cpu')
        m=score(key,trace,lib)
        m.update(start=0,label=key,name=lib.clips[key]['name'],source=path.name,index=i,cost=cost)
        print('TEST',key,i,m['steps'],m['fail'],m['events'],flush=True)
        with (out/'tests.jsonl').open('a') as f:f.write(json.dumps(m)+'\n')
        rank=(not m['passed'],-m['steps'],len(m['fail']),cost)
        if best is None or rank<best:
            best=rank
            assert m['steps']==len(poses)
            os.replace(scratch,out/(key+'.pt'))
            np.savez(out/'actual.npz',poses=torch.stack(poses).cpu().numpy(),names=e.links)
            target=out/(key+'_support.pt')
            torch.save(dict(params=params.cpu(),feedback=ck['feedback'],clip=key,base=digest(RUNS/'fusion_v1/F1.pt')),target)
            (out/'result.json').write_text(json.dumps(dict(checkpoint=str(target),sha256=digest(target),
                train=args.train,metrics={key:m}),indent=2,ensure_ascii=False),encoding='utf8')
        if m['passed']:break
    shutil.copytree(RUNS/'stage_d_m01/library',out/'library')

code=1
try:
    run()
    code=0
except BaseException:
    traceback.print_exc()
finally:
    app.close(exit_code=code)
