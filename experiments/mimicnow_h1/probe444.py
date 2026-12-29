"""Training-only input ablation at initialization or on a frozen candidate."""
from bank44 import ROOT,HERE,Bank,features,read,save,digest,np,Path
from eval443 import reference,MODEL,CHECKPOINT
import sys,os,traceback
U=ROOT/'U444'
def run(folder,model):
    import torch
    import eval44
    from unittest.mock import patch
    from src.parallel_h1 import ParallelH1
    from src.u444 import U444,obs,initialize,TWIST
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan=read(ROOT/'U443/eval_plan.json')
    m=read(ROOT/'U443/library/manifest.json')
    keys=['old_'+k for k,r in m.items() if r['group']=='retained']
    keys+=[k.replace('old_','fix_') for k in keys]
    keys+=['new_'+k for k,r in m.items() if r['pilot']]
    assert len(keys)==198 and all(k.split('_')[1] in read(ROOT/'U443/library/training_ids.json') for k in keys)
    env=ParallelH1(len(keys)*16)
    d=env.device
    blocks=[features(reference(plan[k])) for k in keys]
    bank=Bank(np.concatenate(blocks),list(map(len,blocks)),d)
    meta={k:plan[k] for k in keys}
    actor,_,teacher=initialize(d)
    if model:
        actor=U444(model,d).actor
    @torch.no_grad()
    def transform(s,r,p):
        x=obs(s,r,p)
        if mode=='no_relative':x[:,283:287]=0
        if mode=='no_posture':x[:,283:]=0
        if mode=='no_twist':x[:,TWIST]=0
        if not model:
            if mode=='mask':x[:,TWIST]=0
            if mode in ('bounded','low'):
                x[:,TWIST]=(.5 if mode=='bounded' else .10)*torch.tanh(2*x[:,TWIST])
            x=x[:,:283]
        return x
    all_modes={}
    for mode in (['trained','no_twist','no_relative','no_posture'] if model else ['original','mask','bounded','low']):
        with patch.object(eval44,'obs',transform):
            stats=eval44.evaluate(env,actor if model else teacher,bank,meta)
        groups={}
        for pref in ['old','fix','new']:
            sub=[v for k,v in stats.items() if k.startswith(pref+'_')]
            groups[pref]=dict(passed=sum(v['pass_rate']>=.5 for v in sub),mean=float(np.mean([v['pass_rate'] for v in sub])),n=len(sub))
        print('PROBE',mode,groups,flush=True)
        all_modes[mode]=dict(groups=groups,items=stats)
        save(folder/'results.json',dict(modes=all_modes,sha256=digest(model or CHECKPOINT),script=digest(Path(__file__)),reps=16))
if __name__=='__main__':
    model=Path(sys.argv[1]) if len(sys.argv)>1 else None
    out=U/('post' if model else 'pre')
    out.mkdir(exist_ok=False,parents=True)
    (out/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    status=1
    try:run(out,model);status=0
    except Exception:traceback.print_exc()
    finally:app.close(exit_code=status)
    raise SystemExit(status)
