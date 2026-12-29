"""Seal the last consecutive passing L, then replay against exact U443 matched origins.

python eval444.py --lock adapt
python eval444.py --check
python eval444.py
"""
import argparse,os,traceback
from pathlib import Path
from unittest.mock import patch
import eval443 as baseline
from bank44 import HERE,ROOT,digest,save,read

U=ROOT/'U444'
LOCK=U/'locked.json'
PLAN=U/'eval_plan.json'
historical_protocol=baseline.frozen

def selected():
    lib=read(ROOT/'U443/library/manifest.json')
    master=read(ROOT/'U443/eval_plan.json')
    assert digest(ROOT/'U443/eval_plan.json')==read(ROOT/'U443/eval/audit.json')['plan']
    ids={k for k,r in lib.items() if r['group']=='retained' or r['pilot']}
    data={k:v for k,v in master.items() if k.split('_')[1] in ids}
    assert len(data)==222 and len(ids)==111
    return data

def seal(job):
    assert job.isidentifier()
    folder=U/job
    audit=read(folder/'audit.json')
    result=read(folder/'result.json')
    it=audit['step']
    stamp=read(folder/f'stamp{it:04}.json')
    previous=read(folder/f"stamp{it-read(folder/'protocol.json')['config']['check']:04}.json")
    assert audit['verified'] and audit['gate'] and result['gate'] and stamp['streak']==2
    assert previous['stats']['gate'] and stamp['stats']['gate'] and it==result['rounds']
    model=folder/f'policy{it:04}.pt'
    assert str(model)==stamp['file'] and digest(model)==stamp['sha256']==audit['sha256']
    assert result['parent']==baseline.MODEL and result['protocol']==digest(folder/'protocol.json')
    assert audit['script']==digest(HERE/'trainaudit444.py') and audit['result']==digest(folder/'result.json')
    assert audit['protocol']==result['protocol'] and audit['bank']==digest(U/'bank/training.json')
    assert all(digest(HERE/f)==h for f,h in read(folder/'protocol.json')['dependencies'].items())
    return dict(job=job,checkpoint=str(model),model=digest(model),step=it,parent=baseline.MODEL,
                audit=digest(folder/'audit.json'),protocol=digest(folder/'protocol.json'),
                plan=digest(PLAN),code={f:digest(HERE/f) for f in ('src/u444.py','eval444.py','eval443.py')})

def frozen():
    lock=read(LOCK)
    assert lock==seal(lock['job']) and read(PLAN)==selected()
    info=historical_protocol()
    info['dependencies'].update(lock['code'])
    info.update(checkpoint=lock['checkpoint'],model=lock['model'],training=lock,
                controller='U444.actor.command',lock=digest(LOCK))
    return info

def execute(protocol,out,plan,batches,origins):
    import eval44
    from src import u41,u44,u444
    # Keep the historical grid, rollout, scoring and archive format unchanged.
    def candidate(parent,device):
        assert parent==baseline.CHECKPOINT
        file=Path(protocol['checkpoint'])
        assert digest(file)==protocol['model']
        return u444.U444(file,device)
    with patch.object(eval44,'obs',u444.obs),patch.object(u41,'obs',u444.obs),\
         patch.object(u44,'U44',candidate),\
         patch.object(baseline,'frozen',frozen):
        if out is None:baseline.check_only(plan,batches)
        else:baseline.run(out,protocol,plan,batches,origins)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lock')
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,default=U/'eval')
    args=p.parse_args()
    if args.lock:
        assert not LOCK.exists()
        if not PLAN.exists():save(PLAN,selected())
        assert read(PLAN)==selected()
        lock=seal(args.lock)
        save(LOCK,lock)
        print('LOCKED',lock,flush=True)
        return
    protocol=frozen()
    refs,origins=baseline.historical()
    plan=baseline.load_plan(PLAN,refs)
    batches=baseline.pages(plan,refs)
    if args.check:
        return execute(protocol,None,plan,batches,origins)
    out=args.out.resolve()
    out.mkdir(exist_ok=False)
    (out/'pid.txt').write_text(str(os.getpid()))
    (out/'plan.json').write_bytes(PLAN.read_bytes())
    assert digest(out/'plan.json')==digest(PLAN)
    from isaaclab.app import AppLauncher
    app=AppLauncher(dict(headless=True,device='cuda:0',disable_viewport_updates=True,limit_cpu_threads=2)).app
    rc=1
    try:
        execute(protocol,out,plan,batches,origins)
        rc=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=rc)
    raise SystemExit(rc)
if __name__=='__main__':main()
