"""Frozen Isaac sensitivity probes. Never write to the USD or policy."""
import os,sys,traceback
from pathlib import Path
from unittest.mock import patch
from eval468 import U as BASE,plan,protocol,candidate,read,save,digest,np
U=BASE.parent/'U469'
def group(v):
    return next((s for s in ('单脚支撑','跳跃与落地','落脚制动') if s in v['name']),None)

def run(out):
    import torch,eval44
    from src.parallel_h1 import ParallelH1
    from src.u444 import obs
    from bank44 import features,Bank
    torch.set_num_threads(2)
    p={k:v for k,v in plan(None).items() if group(v)}
    assert len(p)==256
    f=[]
    for k,v in p.items():
        assert digest(Path(v['path']))==v['ref_hash']
        with np.load(v['path']) as a:f.append(features(a['x']))
    e=ParallelH1(len(p)*16)
    actor=candidate(BASE/'selected',e.device)
    bank=Bank(np.concatenate(f),list(map(len,f)),e.device)
    robot=e.robot
    print('API',[j for j in dir(robot) if 'dof' in j],flush=True)
    ids=torch.arange(e.count,dtype=torch.int32)
    leg=[e.read_order[j] for j in (list(range(5,11))+list(range(18,24)))]
    props={}
    for label in ('max_forces','max_velocities','stiffnesses','dampings'):
        get=getattr(robot,'get_dof_'+label)
        props[label]=get().clone()
        print(label,props[label][0,leg],flush=True)
    save(out/'setup.json',dict(properties={k:v[0,e.read_order].tolist() for k,v in props.items()},
        model=protocol(BASE/'selected')['model'],hz=1/e.dt,origins=e.origins.cpu().tolist(),keys=list(p)))
    amp=actor.amp.clone()
    with torch.inference_mode(),patch.object(eval44,'obs',obs):
        for tag,changes,scale in [('base',{},1),('effort',{'max_forces':2},1),('speed',{'max_velocities':2},1),
            ('both',{'max_forces':2,'max_velocities':2},1),('servo',{'stiffnesses':1.5,'dampings':1.225},1),
            ('wide',{},1.25),('narrow',{},.75),('repeat',{},1)]:
            for name,x in props.items():
                y=x.clone()
                y[:,leg]*=changes.get(name,1)
                getattr(robot,'set_dof_'+name)(y,ids.to(y.device))
                assert torch.allclose(getattr(robot,'get_dof_'+name)(),y)
            actor.amp[3:]=scale*amp[3:]
            results=eval44.evaluate(e,actor,bank,p,dir=out)
            save(out/(tag+'.json'),results)
            print(tag,sum(v['pass_rate']>=.5 for v in results.values()),flush=True)
    assert digest(Path(protocol(BASE/'selected')['checkpoint']))==protocol(BASE/'selected')['model']

if __name__=='__main__':
    out=U/sys.argv[1]
    assert sys.argv[1].isidentifier()
    out.mkdir()
    (out/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        run(out)
        rc=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=rc)
    raise SystemExit(rc)
