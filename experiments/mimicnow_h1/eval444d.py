"""Evaluate 82 held-out or diagnostic sources plus 22 legacy replays on the historical grid."""
from pathlib import Path
import sys,os,traceback
from unittest.mock import patch
import eval444,eval443
from bank44 import ROOT,HERE,read,save,digest
U=ROOT/'U444d'
U.mkdir(exist_ok=True)
def protocol(tag):
    p=original()
    if tag=='final':
        locked=read(ROOT/'U444c/locked.json')
        assert digest(HERE/'train444c.py')==locked['script']
        assert digest(Path(locked['file']))==locked['sha256']
        p.update(model=locked['sha256'],checkpoint=locked['file'],training=locked,lock=digest(ROOT/'U444c/locked.json'))
    else:assert tag=='before'
    p['dependencies']['eval444d.py']=digest(Path(__file__))
    return p
original=eval444.frozen
def selection():
    lib=ROOT/'U443/library'
    for f,h in read(lib/'seal.json')['inputs'].items():assert digest(lib.parent/f)==h
    split=read(lib/'split.json')
    master=read(ROOT/'U443/eval_plan.json')
    manifest=read(lib/'manifest.json')
    plan={}
    ids=set(read(lib/'training_ids.json'))
    assert len(ids)==327
    for g in ['validation','blind','historical','diagnostic']:
        for k in split[g]:
            assert k not in ids
            for prefix in (['old','fix'] if g in ('historical','diagnostic') else ['new']):
                name=prefix+'_'+k
                plan[name]=dict(master[name],group=('legacy_'+g if prefix=='old' else g))
                assert plan[name]['ref_hash']==manifest[k]['previous_hash' if prefix=='old' else 'ref_hash']
    assert len(plan)==104
    return plan
def run(tag):
    out=U/tag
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
        with patch.object(eval444,'frozen',lambda:protocol(tag)):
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
    out=U/tag
    spec=protocol(tag)
    summary=read(out/'summary.json')
    assert all(summary[k]==v for k,v in spec.items())
    assert selection()==read(out/'plan.json') and digest(out/'plan.json')==summary['plan']
    actor=U444(spec['checkpoint'],'cpu').actor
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
    assert len(results)==104
    save(out/'audit.json',dict(verified=True,items=results,model=spec['model'],summary=digest(out/'summary.json'),plan=summary['plan'],repetitions=16))
    print(tag,summary['groups'],max(v['cmd_error'] for v in results.values()))
if __name__=='__main__':
    (audit if '--audit' in sys.argv else run)(sys.argv[1])
