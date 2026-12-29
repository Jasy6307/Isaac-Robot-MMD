"""Compare U4.4.2b learning rates by the 87 training clips only. No held-out measurements."""
from pathlib import Path
from bank44 import CP,HASH,HERE,ROOT,digest,read,save,event
from train442b import workspace

RUN=ROOT/'U442b'
RATES={'lr025':.000025,'lr050':.000050,'lr075':.000075,'lr120':.00012}
RULE='old losses=0, positive drop<=.01, within .002 of top final U44 score, then mean new at 12 and 24, then final score then smaller rate'

def rank(rows):
    eligible=[r for r in rows if not r['lost'] and r['forgot']<=.01]
    if not eligible:raise ValueError('No L candidate preserved the old group')
    top=max(r['score'] for r in eligible)
    return max((r for r in eligible if r['score']>=top-.002),
               key=lambda r:(r['early'],r['score'],-r['lr']))

def validate(job,n,lr,perf=False):
    folder=RUN/job
    cmd=read(RUN/(job+'_launch.json'))
    cfg=read(folder/'CL/config.json')
    recipe=read(folder/'protocol.json')
    ctrl=recipe['config']
    assert cfg['recipe']==recipe and cmd['config']==ctrl
    assert digest(HERE/'train442b.py')==cmd['launcher']
    assert cfg['parent']==cmd['base']==recipe['parent']==digest(CP)==HASH
    assert cfg['size']=='L' and cfg['method']=='C' and cfg['actor_params']==1479439
    assert cfg['params']==2955792 and cfg['init_delta']<.0005
    assert cfg['step_size']==24*n and cfg['n']==n and cfg['seed']==4401
    assert ctrl==dict(job=job,arms=['CL'],pilot='U44pilot',n=n,rounds=9 if perf else 36,
                      check=12,seed=4401,perf=perf,distill=.22,lr=lr,bank_slots=5000 if perf else 0)
    assert recipe['seal']==digest(ROOT/'U44pilot/seal.json')
    assert all(digest(HERE/f)==h for f,h in recipe['files'].items())
    names=read(folder/'cache/clips.json')
    assert len(names)==87 and sum(m['group']=='old' for m in names.values())==75
    assert {m['group'] for m in names.values()}=={'old','new'}
    data=read(folder/'CL/result.json')
    assert data['run']==job+'_CL' and data['step']==data['rounds']==len(data['timings'])==ctrl['rounds']
    assert all(data[k]==cfg[k] for k in ('size','method','params','actor_params','seed','n'))
    assert list(names)==list(data['samples']) and sum(data['samples'].values())==n*24*data['step']
    assert sum(data['timings'])==data['seconds'] and min(data['timings'])>0
    chosen=data['timings'][2 if perf else 0:]
    assert data['sps']==round(n*24*len(chosen)/sum(chosen))
    return data

def assess(job,n,lr):
    from trials44 import audit
    from eval44 import groups
    a=validate(job,n,lr)
    path=RUN/job/'CL'
    proof=audit(path)
    file=path/'policy0036.pt'
    assert digest(file)==proof['checkpoint']
    base=read(path.parent/'baseline.json')
    assert base==read(path/'check0000.json')
    for it in [0,12,24,36]:
        g=read(path/f'check{it:04}.json')
        assert all(v['reps']==n//87 for v in g.values())
        assert a['checks'][str(it)]==groups(g,base)
    q=a['checks']['36']
    score=q['new']+.2*q['new_steps']+q['old']-2*q['forgot']
    early=(a['checks']['12']['new']+a['checks']['24']['new'])/2
    return dict(job=job,n=n,lr=lr,file=str(file),sha256=proof['checkpoint'],score=score,early=early,
                seconds=a['seconds'],sps=a['sps'],free_pct=a['free_pct'],checks=a['checks'],**q),proof

def no_replace(path,obj):
    if path.exists():
        if read(path)!=obj:raise ValueError('Existing evidence differs: '+str(path))
    else:save(path,obj)

def select():
    import torch
    torch.set_num_threads(2)
    workspace()
    items=[];audits={}
    for job,lr in RATES.items():
        row,proof=assess(job,8192,lr)
        print(job,'new',[round(v['new'],4) for v in row['checks'].values()],'old',
              row['old'],'drop',row['forgot'],'sps',row['sps'])
        items.append(row)
        audits[job]=proof
    assert all(read(RUN/k/'cache/clips.json')==read(RUN/'lr050/cache/clips.json') for k in RATES)
    # The PhysX replay may differ at floating point precision; compare measured pass rates.
    baseline={k:{name:v['pass_rate'] for name,v in read(RUN/k/'baseline.json').items()} for k in RATES}
    assert all(baseline[k]==baseline['lr050'] for k in RATES)
    winner=rank(items)
    no_replace(RUN/'lr_audit.json',audits)
    dst=RUN/'lr_choice.json'
    new=not dst.exists()
    no_replace(dst,dict(best=winner,items=items,rule=RULE,script=digest(Path(__file__)),
                        proof=digest(RUN/'lr_audit.json')))
    if new:
        event('select',winner['job']+'_CL',f"初始学习率 {winner['lr']:.6f} · 旧组 {winner['old']:.2%} · 新组 {winner['new']:.2%} · 只使用训练组")
    return winner

if __name__=='__main__':select()
