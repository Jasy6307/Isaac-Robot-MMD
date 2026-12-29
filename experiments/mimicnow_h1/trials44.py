"""CPU verification and reproducible reset probabilities, independent of the final test bank."""
from bank44 import *
import torch
from src.u44 import models,sampling

def audit(folder,rounds=36,period=12):
    arm=folder.name
    cfg=read(folder/'config.json')
    n=cfg['n']
    assert cfg['schema']=='u44.1' and cfg['parent']==HASH and cfg['step_size']==24*n
    job=folder.parent
    ctrl=read(job/'protocol.json')
    assert ctrl==cfg['recipe']
    for file,h in ctrl['files'].items():assert digest(HERE/file)==h
    pilot=ROOT/ctrl['config']['pilot']
    assert digest(pilot/'seal.json')==ctrl['seal']
    assert all(digest(pilot/f)==s for f,s in read(pilot/'seal.json').items())
    data=read(folder/'result.json')
    assert data['step']==rounds==ctrl['config']['rounds'] and cfg['seed']==4401
    assert period==ctrl['config']['check'] and rounds%period==0
    names=read(job/'cache/clips.json')
    keys=list(names)
    old=torch.tensor([item['group']=='old' for item in names.values()])
    base=read(job/'baseline.json')
    assert list(base)==keys==list(data['samples'])
    def rates(sample):return torch.tensor([sample[k]['pass_rate'] for k in keys])
    foundation=torch.tensor([k in ('C02','C03','C04','C09','C10','C12','C13','C14') for k in keys])
    stats={}
    torch.manual_seed(cfg['seed'])
    actor,critic,teacher=models(cfg['size'],'cpu')
    weights=actor.state_dict()
    old_count=0
    for i in range(0,rounds+1,period):
        m=read(folder/f'check{i:04}.json')
        assert list(m)==keys
        r=rates(m)
        p=sampling(arm[0],old,rates(base),r,foundation)
        assert torch.isclose(p.sum(),torch.tensor(1.))
        row=dict(old=float(r[old].mean()),new=float(r[~old].mean()),lost={k:base[k]['pass_rate']-m[k]['pass_rate'] for j,k in enumerate(keys)
            if old[j] and base[k]['pass_rate']>m[k]['pass_rate']},next_reset_probabilities=dict(zip(keys,p.tolist())))
        assert abs(row['old']-data['checks'][str(i)]['old'])<1.e-6 and abs(row['new']-data['checks'][str(i)]['new'])<1.e-6
        if i:
            f=folder/f'policy{i:04}.pt'
            cp=torch.load(f,weights_only=True,map_location='cpu')
            assert cp['step']==i and cp['parent']==HASH and cp['checkpoints'][str(i)]==data['checks'][str(i)]
            assert cp['seen'].sum().item()==n*24*i
            now=int(cp['seen'][old].sum())
            row[f'old_fraction_last_{period}']=(now-old_count)/(n*24*period)
            old_count=now
            assert (now==0)==(arm[0]=='A')
            assert all(torch.isfinite(v).all() for name in ('model','critic') for v in cp[name].values())
            assert all(int(v['step'])==i*4*6 for opt in ('pa','pc') for v in cp[opt]['state'].values())
            row['sha256']=digest(f)
        stats[str(i)]=row
    assert cp['seen'].tolist()==list(data['samples'].values())
    assert read(folder/'latest.json')['sha256']==digest(f)
    change=(cp['model']['net.6.weight']-weights['net.6.weight']).abs()
    assert float(change.max())>0
    fresh=None
    if arm[1]!='S':
        fresh=float(change[:,128:].max())
        assert fresh>0 and float((cp['model']['net.0.weight'][256:]-weights['net.0.weight'][256:]).abs().max())>0
    return dict(arm=arm,actor=cfg['actor_params'],params=cfg['params'],init_delta=cfg['init_delta'],expanded_output_max_change=fresh,
        checks=stats,source=ctrl['files'],checkpoint=digest(f),seen=sum(data['samples'].values()),sps=data['sps'],free_pct=data['free_pct'])

if __name__=='__main__':
    torch.set_num_threads(2)
    import sys
    if sys.argv[1:] in (['--default-gate'],['--default-full']):
        full=sys.argv[1]=='--default-full'
        profile=read(RUN/'profile.json')
        path=RUN/('default_full' if full else 'default_gate')/profile['arm']
        cfg=read(path/'config.json')
        assert cfg['n']==profile['n'] and cfg['recipe']['config']['bank_slots']==0
        proof=audit(path) if full else audit(path,12,4)
        assert proof['seen']==profile['n']*24*(36 if full else 12)
        assert digest(RUN/'forget2/CS/policy0036.pt')==read(RUN/'size_choice.json')['best']['weights']
        save(path.parent/'audit.json',proof)
        print('DEFAULT VERIFIED',profile['arm'],profile['n'],proof['seen'],proof['sps'],proof['free_pct'])
        raise SystemExit
    assert len(sys.argv)==1
    paths=[RUN/'forget2'/a for a in ('AS','BS','CS','DS')]
    if (RUN/'size_choice.json').is_file():
        paths.extend(RUN/'size'/v['arm'] for v in read(RUN/'size_choice.json')['items'][1:])
    evidence={}
    for p in paths:
        v=audit(p)
        evidence[p.name]=v
        print(p.name,v['actor'],v['params'],v['init_delta'],v['expanded_output_max_change'],v['seen'])
    save(RUN/f'trials{len(paths)}.json',evidence)
