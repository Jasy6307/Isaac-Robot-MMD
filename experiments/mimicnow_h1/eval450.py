"""Evaluate 327 train, 81 held-out and 24 sealed new sources on the historical grid."""
from pathlib import Path
import sys,os,traceback
from unittest.mock import patch
import eval444,eval443
from bank44 import ROOT,HERE,read,save,digest
U=ROOT/'U450'
F=U/'fresh'
def protocol(tag):
    from eval445 import protocol as current
    p=current('final')
    if tag!='A':
        assert tag in ('B','C','B144','C144')
        group='Cplus' if tag=='C' else tag[0]
        lock=read(U/group/'locked.json')
        if group=='Cplus':
            assert digest(HERE/'continue450.py')==lock['script']
            assert digest(HERE/'train450.py')==lock['base_script']
        else:assert digest(HERE/'train450.py')==lock['script']
        result=read(U/group/'result.json')
        ck=result['checks']['144'] if tag.endswith('144') else result['selected']
        assert ck['sha256']==digest(Path(ck['file']))
        assert result['parent']==(None if tag[0]=='C' else p['model'])
        p.update(model=ck['sha256'],checkpoint=ck['file'],training=ck,lock=digest(U/group/'locked.json'))
    p['dependencies']['eval450.py']=digest(Path(__file__))
    p.update(tag=tag,seal=digest(F/'seal.json'))
    return p

def selection():
    import eval444c,eval444d
    for name,h in read(F/'seal.json').items():assert digest(F/name)==h
    train={k:v for k,v in eval444c.selection().items() if not k.startswith('old_')}
    held={k:v for k,v in eval444d.selection().items() if v['group'] in ('validation','blind','historical')}
    fresh=read(F/'plan.json')
    assert (len(train),len(held),len(fresh))==(327,81,24)
    return {**train,**held,**fresh}

def candidate(file,device):
    import torch
    from src.u444 import Policy,NOBS
    ck=torch.load(file,map_location='cpu',weights_only=True)
    if ck['schema']=='u444.1':assert digest(Path(file))==read(ROOT/'U445/locked.json')['sha256']
    else:
        assert ck['schema']=='u450.1' and ck['nobs']==NOBS
        assert ck['parent']==(None if ck['size']=='C' else read(ROOT/'U445/locked.json')['sha256'])
    actor=Policy()
    actor.load_state_dict(ck['model'],strict=True)
    from types import SimpleNamespace
    return SimpleNamespace(actor=actor.to(device).eval())

def run(tag):
    out=U/('eval_'+tag)
    spec=protocol(tag)
    out.mkdir()
    (out/'pid.txt').write_text(str(os.getpid()))
    save(out/'plan.json',selection())
    refs,origins=eval443.historical()
    plan=eval443.load_plan(out/'plan.json',refs)
    pages=eval443.pages(plan,refs)
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        from src import u444
        delegate=candidate
        with patch.object(eval444,'frozen',lambda:protocol(tag)),patch.object(u444,'U444',lambda f,d: delegate(f,d)):
            eval444.execute(spec,out,plan,pages,origins)
        rc=0
    except Exception:traceback.print_exc()
    finally:app.close(exit_code=rc)

def audit(tag):
    import torch,numpy as np
    from src.u444 import U444,obs
    from src.kinematics import Kinematics
    from src.robot import load
    from audit444 import replay,inspect_clip
    torch.set_num_threads(2)
    out=U/('eval_'+tag)
    spec=protocol(tag)
    summary=read(out/'summary.json')
    assert all(summary[k]==v for k,v in spec.items())
    assert selection()==read(out/'plan.json') and digest(out/'plan.json')==summary['plan']
    actor=candidate(spec['checkpoint'],'cpu').actor
    refs,origins=eval443.historical()
    plan=selection()
    fk=Kinematics(load())
    results={}
    with torch.inference_mode():
        for i,page in enumerate(eval443.pages(plan,refs)):
            records={}
            for slot,key in page.items():
                results[key],records[key]=inspect_clip(out,key,plan[key],summary['items'][key],i,slot,origins,fk)
            errors=replay(actor,records,obs)
            for k,e in errors.items():results[k]['cmd_error']=e
    assert len(results)==432
    save(out/'audit.json',dict(verified=True,items=results,model=spec['model'],summary=digest(out/'summary.json'),plan=summary['plan'],repetitions=16))
    print(tag,summary['groups'],max(v['cmd_error'] for v in results.values()))
if __name__=='__main__':
    (audit if '--audit' in sys.argv else run)(sys.argv[1])
