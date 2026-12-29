"""Training-only, paired, observation ablations. Never writes a policy or alters formal scores."""
from bank44 import ROOT,Path,save,digest,read,np
import os,sys
U=ROOT/'U443'
OUT=U/'probes'
def run():
    import torch
    import eval44
    from eval443 import pack,MODEL,CHECKPOINT,WIDTH,REPS
    from src.parallel_h1 import ParallelH1
    from src.u44 import U44
    from src.u41 import obs
    from unittest.mock import patch
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    assert digest(CHECKPOINT)==MODEL and read(U/'eval/audit.json')['verified']
    plan=read(U/'eval_plan.json')
    lib=read(U/'library/manifest.json')
    pilot=[k for k,m in lib.items() if m['pilot']]
    old=[k for k,m in lib.items() if m['group']=='retained']
    assert len(pilot)==24 and len(old)==87
    assert set(pilot+old)<=set(read(U/'library/training_ids.json'))
    for k in pilot:
        f=U/'control'/(k+'.npz')
        m=read(f.with_suffix('.json'))
        plan['proj_'+k]=dict(path=str(f),ref_hash=m['ref_hash'],name=k,group='control')
    env=ParallelH1(WIDTH*REPS)
    actor=U44(CHECKPOINT,env.device).actor
    mask=[start+j for start in (13,44,90,121) for j in (15,28)]
    def transform(s,row,prev):
        features=obs(s,row,prev)
        if mode in ('relative','both'):
            w,x,y,z=s[:,3:7].unbind(-1)
            # First two columns of the measured rotation, expressed in target axes.
            colx=torch.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),1)
            coly=torch.stack((2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)),1)
            ref=row[:,3:12].reshape(-1,3,3)
            cx=torch.bmm(colx[:,None],ref).squeeze(1)
            cy=torch.bmm(coly[:,None],ref).squeeze(1)
            features[:,9:13]=(4*torch.stack((cy[:,2],cx[:,2],cx[:,1],1-cx[:,0]),1)).clamp(-5,5)
        if mode in ('mask','both'):features[:,mask]=0.
        return features
    groups={};items={}
    for cohort,keys in [('pilot',pilot),('retained',old)]:
        modes=(['raw','proj'] if cohort=='pilot' else ['old'])+['native','relative','mask','both']
        for mode in modes:
            prefix=mode if mode in ('raw','proj','old') else ('new' if cohort=='pilot' else 'fix')
            page={i:prefix+'_'+k for i,k in enumerate(keys)}
            bank,meta=pack(page,plan,env.device)
            with patch.object(eval44,'obs',transform):
                stats=eval44.evaluate(env,actor,bank,meta)
            data={k:stats[prefix+'_'+k] for k in keys}
            tag=cohort+'_'+mode
            groups[tag]=dict(n=len(keys),majority=sum(r['pass_rate']>=.5 for r in data.values()),
                           **{f:float(np.mean([r[f] for r in data.values()])) for f in ('pass_rate','completed','xy','q')})
            items[tag]=data
            print(tag,groups[tag],flush=True)
    assert digest(CHECKPOINT)==MODEL
    save(OUT/'results.json',dict(groups=groups,items=items,model=MODEL,script=digest(Path(__file__)),
         origins=env.origins.cpu().numpy().tolist(),keys=[pilot,old],control_inputs={k:plan['proj_'+k] for k in pilot}))
if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    (OUT/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    status=1
    try:run();status=0
    except Exception:
        import traceback
        traceback.print_exc()
    finally:app.close(exit_code=status)
