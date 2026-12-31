"""Evaluate 327 train, 81 held-out and 24 sealed new sources on the historical grid."""
from pathlib import Path
import sys,os,traceback
from unittest.mock import patch
import eval444,eval443
from bank44 import ROOT,HERE,read,save,digest
import eval450
U=ROOT/'U451'
F=eval450.F
selection=eval450.selection

def protocol(tag):
    if tag in ('A','B'):
        p=eval450.protocol(tag)
    else:
        assert tag in ('C','last','C1080','matchB')
        p=eval450.protocol('C')
        result=read(U/'result.json')
        lock=read(U/'locked.json')
        assert result['parent'] is None and result['base_sha256']==p['model']
        assert result['rounds']>=1920
        assert lock['script']==digest(HERE/'train451.py')
        assert lock['bank']==digest(ROOT/'U450/c_bank/seal.json')
        if tag=='C1080':ck=result['checks']['1080']
        elif tag=='matchB':
            first=min(int(i) for i,v in result['checks'].items() if v['total']>=319)
            ck=result['checks'][str(first)]
        elif tag=='last':ck=result['checks']['1920']
        else:ck=result['selected']
        if tag=='C':assert all(ck[k]==lock[k] for k in ck)
        assert digest(Path(ck['file']))==ck['sha256']
        p.update(tag=tag,training=ck,model=ck['sha256'],checkpoint=ck['file'],lock=digest(U/'locked.json'))
    p['dependencies']['eval451.py']=digest(Path(__file__))
    return p
candidate=eval450.candidate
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
