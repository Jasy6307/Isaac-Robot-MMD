"""U4.6.6 audited configuration and opt-in independent 36-round reproduction."""
from profile466 import U,measure,digest,read,save,HERE,np
from bank466 import SEAL,verify
from collections import defaultdict
from pathlib import Path
import argparse,sys

def select():
    rule=read(U/'protocol.json')
    comparison=read(U/'comparison.json')
    chosen=comparison['winner']
    assert chosen=='teacher' and comparison['trials'][chosen]['eligible']
    runs=[measure(f.parent) for f in sorted(U.glob('*/result.json'))]
    groups=defaultdict(list)
    for r in runs:
        if r['mode']==chosen:groups[r['n']].append(r)
    options={}
    for n,rows in sorted(groups.items()):
        full=[r for r in rows if r['rounds']==36]
        if not full:continue
        margin=min(r['margin'] for r in rows)
        sps=round(n*24*34*len(full)/sum(r['steady'] for r in full))
        options[str(n)]=dict(n=n,ids=[r['id'] for r in full],margin=margin,sps=sps,eligible=10<=margin<=14)
        print(options[str(n)])
    best=max((v for v in options.values() if v['eligible']),key=lambda v:(v['sps'],v['margin']))
    print('winner',best)
    return best,options,runs
def release():
    import c1
    state=c1.state()
    best,options,runs=select()
    n=best['n']
    assert len(best['ids'])>=2
    data=read(U/'final_audit.json')
    assert data['n']==n and data['passed']
    profile=dict(name='U4.6.6',network='L',parent=read(U/'protocol.json')['model'],dataset=SEAL,features=digest(U/'bank.json'),
        envs=n,physics_hz=120,control_hz=30,horizon=24,minibatches=6,epochs=4,samples=n*24,minibatch=n*4,
        seed=450,mode='teacher',old_reset=.30,teacher_weight=.22,teacher_reference_min=.90,teacher_std=.10,
        actor_initial_lr=state['pa']['param_groups'][0]['lr'],critic_lr=state['pc']['param_groups'][0]['lr'],
        warm_start='C1 Adam + CUDA RNG',trainer=digest(HERE/'train466.py'),certified_rounds=36,
        comparison=digest(U/'comparison.json'),protocol=digest(U/'protocol.json'),
        measured=best,full=options,runs=runs,final=digest(U/'final_audit.json'))
    save(U/'defaults.json',profile)
    return profile
def defaults():
    verify()
    cfg=read(U/'defaults.json')
    for f,h in read(U/'bank.json')['files'].items():
        assert digest(U/f)==h
    assert cfg['protocol']==digest(U/'protocol.json') and cfg['comparison']==digest(U/'comparison.json')
    assert cfg['envs']==cfg['measured']['n']==read(U/'final_audit.json')['n']
    assert cfg['trainer']==digest(HERE/'train466.py') and cfg['features']==digest(U/'bank.json')
    assert cfg['final']==digest(U/'final_audit.json') and cfg['dataset']==SEAL
    assert cfg['parent']==read(U/'bank.json')['model'] and cfg['measured']['eligible']
    return cfg
if __name__=='__main__':
    p=argparse.ArgumentParser()
    action=p.add_mutually_exclusive_group()
    action.add_argument('--select',action='store_true')
    action.add_argument('--release',action='store_true')
    action.add_argument('--reproduce')
    a=p.parse_args()
    if a.select:select()
    else:
        if a.release:release()
        cfg=defaults()
        print(cfg['measured'])
        if a.reproduce:
            assert a.reproduce.isidentifier() and not (U/a.reproduce).exists()
            import train466
            sys.argv=['train466.py',a.reproduce,str(cfg['envs']),cfg['mode'],'--trial']
            train466.main()
