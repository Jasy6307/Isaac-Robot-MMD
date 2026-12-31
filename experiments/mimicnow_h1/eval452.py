"""Evaluate 327 train, 81 held-out and 24 sealed new sources on the historical grid."""
from pathlib import Path
import sys,os,traceback
from unittest.mock import patch
import eval444,eval443
from bank44 import ROOT,HERE,read,save,digest
import eval450
import eval451
U=ROOT/'U452'
F=U/'novel'
def selection(tag):
    if tag.startswith('novel_'):
        for name,h in read(F/'seal.json').items():assert digest(F/name)==h
        return read(F/'plan.json')
    return eval450.selection()

def protocol(tag):
    group=tag.split('_')[-1]
    assert group in ('A','B','C450','C452')
    p=eval451.protocol(group if group in ('A','B') else 'last')
    if group=='C452':
        lock=read(U/'locked.json')
        assert lock['script']==digest(HERE/'train452.py')
        assert lock['bank']==digest(ROOT/'U450/c_bank/seal.json')
        result=read(U/'result.json')
        assert result['parent'] is None and result['seed']==452 and result['rounds']==1920
        assert lock['step']==1920 and lock['sha256']==digest(Path(lock['file']))==result['checks']['1920']['sha256']
        p.update(model=lock['sha256'],checkpoint=lock['file'],training=lock,lock=digest(U/'locked.json'))
    p['tag']=tag
    if tag.startswith('novel_'):p['seal']=digest(F/'seal.json')
    p['dependencies']['eval452.py']=digest(Path(__file__))
    return p
candidate=eval450.candidate
def run(tag):
    out=U/('eval_'+tag)
    spec=protocol(tag)
    out.mkdir()
    (out/'pid.txt').write_text(str(os.getpid()))
    save(out/'plan.json',selection(tag))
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
    assert selection(tag)==read(out/'plan.json') and digest(out/'plan.json')==summary['plan']
    actor=candidate(spec['checkpoint'],'cpu').actor
    refs,origins=eval443.historical()
    plan=selection(tag)
    fk=Kinematics(load())
    results={}
    with torch.inference_mode():
        for i,page in enumerate(eval443.pages(plan,refs)):
            records={}
            for slot,key in page.items():
                results[key],records[key]=inspect_clip(out,key,plan[key],summary['items'][key],i,slot,origins,fk)
            errors=replay(actor,records,obs)
            for k,e in errors.items():results[k]['cmd_error']=e
    assert len(results)==(24 if tag.startswith('novel_') else 432)
    save(out/'audit.json',dict(verified=True,items=results,model=spec['model'],summary=digest(out/'summary.json'),plan=summary['plan'],repetitions=16))
    print(tag,summary['groups'],max(v['cmd_error'] for v in results.values()))
if __name__=='__main__':
    (audit if '--audit' in sys.argv else run)(sys.argv[1])
