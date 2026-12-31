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
    from src.spec import convert
    from src.u42 import FootSensors
    summary=read(U/'diagnosis.json')
    data={v['id']:v for v in summary['rows'] if v['category']=='跳跃与落地' and v['peak_cm']>10}
    assert len(data)==10
    p={k:v for k,v in plan(None).items() if k in data}
    refs=[]
    for k,v in p.items():
        with np.load(v['path']) as z:refs.append(features(z['x']))
    e=ParallelH1(len(p)*16)
    actor=candidate(BASE/'selected',e.device)
    sensor=FootSensors(e)
    with torch.inference_mode(),patch.object(eval44,'obs',obs):
        for tag,scale in [('base',None),('sham',0.),('half',.5),('full',1.),('reference_flight',None),('reference_landing',None),('repeat',None)]:
            frame=[0]
            shifts=[data[k]['takeoff' if tag=='reference_flight' else 'landing'] if tag.startswith('reference') else 0 for k in p]
            seq=[r[j:] for r,j in zip(refs,shifts)]
            bank=Bank(np.concatenate(seq),list(map(len,seq)),e.device)
            events={}
            for idx,k in enumerate(p):
                v=data[k]
                events.setdefault(v['takeoff'],[]).append((idx,max(0.,v['ref_vz']-v['vz1'])))
            def advance(cmd):
                z,sole,force=sensor.advance(cmd)
                t=frame[0]
                if scale is not None and t in events:
                    vel=e.robot.get_root_velocities().clone()
                    ids=[]
                    for j,dv in events[t]:
                        ii=e.ids[j::len(p)]
                        ids.append(ii)
                        offset=vel.new_tensor([0.,0.,scale*dv])
                        vel[ii.long(),:3]+=convert(offset,inverse=True)
                    e.robot.set_root_velocities(vel,torch.cat(ids).contiguous())
                    z=e.state()
                frame[0]+=1
                return z,sole,force
            from types import SimpleNamespace
            with patch.object(eval44,'FootSensors',lambda env:SimpleNamespace(advance=advance)):
                results=eval44.evaluate(e,actor,bank,p,dir=out)
            save(out/(tag+'.json'),results)
            print(tag,sum(v['pass_rate']>=.5 for v in results.values()),sum(sum(v['outcomes']) for v in results.values()),np.mean([v['completed'] for v in results.values()]),flush=True)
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
