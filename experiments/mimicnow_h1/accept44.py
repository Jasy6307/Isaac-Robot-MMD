"""Independent test pass of all arms after model selection at 16 matched origins per motion."""
import os,traceback,argparse
from bank44 import *

TAKES=['E06','B02','A17','R01','R09','R12']

def inputs():
    small=read(RUN/'forget_choice.json')
    sizes=read(RUN/'size_choice.json')
    assert small['script']==sizes['script']==digest(HERE/'choose44.py')
    chosen=small['best']['arm']
    assert sizes['items'][0]==small['best']
    files={'U43':dict(file=str(CP),sha256=HASH)}
    for c in small['items']+sizes['items'][1:]:
        f=Path(c['file'])
        assert digest(f)==c['weights']
        files[c['arm']]=dict(file=str(f),sha256=c['weights'])
    seal=read(ROOT/'U44pilot/seal.json')
    assert all(digest(ROOT/'U44pilot'/k)==v for k,v in seal.items())
    return dict(files=files,selection=digest(RUN/'size_choice.json'),best=sizes['best']['arm'],
        clips=TAKES,layouts={'forget':['U43','AS',chosen],'size':[chosen[0]+s for s in 'SML']},
        pilot=digest(ROOT/'U44pilot/seal.json'),repetitions=16,script=digest(Path(__file__)))

def run(out,plan):
    import torch
    from src.u43 import U43
    from src.u44 import U44
    from src.parallel_h1 import ParallelH1
    from eval44 import library,evaluate,groups
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    bank,meta=library('U44pilot',True,'cuda:0',out)
    m=len(meta)
    assert m==109 and len(set(v['source'] for v in meta.values()))==m
    # No original or held-out clip triggers the optional U4.3.2 branch.
    max_angle=float(bank.data[:,[33,46]].abs().rad2deg().amax())
    assert max_angle<=1.
    keep=plan['clips']
    plan.update(items={},names={k:meta[k]['name'] for k in keep},max_twist_deg=max_angle)
    class Recorded(ParallelH1):
        capture=None
        def state(self):
            s=super().state()
            if self.capture is not None:self.capture.append(s.clone())
            return s
    env=Recorded(m*plan['repetitions'])
    baseline=None
    for key,runinfo in plan['files'].items():
        dest=out/key
        dest.mkdir()
        model=(U43 if key=='U43' else U44)(Path(runinfo['file']),env.device).actor
        assert digest(Path(runinfo['file']))==runinfo['sha256']
        requested=[]
        send=model.command
        def capture(action,prev,row):
            cmd,u=send(action,prev,row)
            requested.append(cmd[:m].clone())
            return cmd,u
        model.command=capture
        env.capture=[]
        data=evaluate(env,model,bank,meta,keep,dest)
        # Drop the single elevated contact clearing step; include the restored state.
        assert len(env.capture)==len(requested)+2
        s=torch.stack(env.capture[1:])
        env.capture=None
        assert torch.isfinite(s).all()
        raw=dest/'raw.npz'
        np.savez(raw,initial=s[0].cpu().numpy(),states=s[:,:m].cpu().numpy(),cmd=torch.stack(requested).cpu().numpy(),
                 roots=s[1:,:,:10].cpu().numpy(),origins=env.origins.cpu().numpy(),
                 qerr=torch.stack([(z[:,13:44]-bank(torch.arange(env.count,device=env.device)%m,
                  bank.lengths[torch.arange(env.count,device=env.device)%m].clamp_max(i+1))[:,18:49]).abs().mean(-1).rad2deg()
                  for i,z in enumerate(s[1:])]).cpu().numpy())
        del s
        if baseline is None:baseline=data
        scores=groups(data,baseline)
        brief={k:{f:v for f,v in item.items() if f not in ('durations','outcomes','movie')} for k,item in data.items()}
        save(dest/'summary.json',dict(raw=digest(raw),model=runinfo['sha256'],scores=scores,items=data))
        plan['items'][key]={k:data[k]['movie'] for k in keep}
        text=f"原组 {scores['old']:.2%}　新增 {scores['new']:.2%}　原留出 {scores['blind']:.2%}　新留出 {scores['test']:.2%}"
        event('check',key if key=='U43' else '复验_'+key,text,stage='final',method=key[0] if key!='U43' else '',size=key[-1] if key!='U43' else 'S',
            n=env.count,step=0 if key=='U43' else 36,rounds=36,items=brief,**scores)
    assert inputs()['files']==plan['files']
    save(out/'plan.json',plan)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--folder',default='review')
    name=cli.parse_args().folder
    assert name.isidentifier()
    plan=inputs()
    out=RUN/name
    out.mkdir()
    save(out/'protocol.json',plan)
    (out/'kit0.pid').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    code=1
    try:
        run(out,plan)
        code=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=code)
