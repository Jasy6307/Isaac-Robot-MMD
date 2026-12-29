"""Create two explicitly labelled warm starts for the recovery intervention only.
The A actor and critic are identical in both branches. Optimizers and sample counters
are new. The frozen teacher and the per-motion target rates remain the unadapted U43.
"""
import torch
from bank44 import *
from src.u44 import models

def setup():
    parent=RUN/'forget2'
    name='repair'
    dest=RUN/name
    dest.mkdir()
    protocol=read(parent/'protocol.json')
    assert all(digest(HERE/f)==h for f,h in protocol['files'].items())
    cfg=protocol['config']
    cfg.update(job=name,arms=['CS','DS'],rounds=12,check=6)
    save(dest/'protocol.json',protocol)
    info=read(parent/'AS/latest.json')
    original=parent/'AS'/info['file']
    assert digest(original)==info['sha256'] and info['file']=='policy0036.pt'
    obj=torch.load(original,map_location='cpu',weights_only=True)
    actor,critic,_=models('S','cpu')
    actor.load_state_dict(obj['model'])
    critic.load_state_dict(obj['critic'])
    pa=torch.optim.Adam(actor.parameters(),lr=cfg['lr'],fused=True)
    pc=torch.optim.Adam(critic.parameters(),lr=.00045,fused=True)
    rates=read(parent/'baseline.json')
    save(dest/'baseline.json',rates)
    state=dict(step=0,model=actor.state_dict(),critic=critic.state_dict(),pa=pa.state_dict(),pc=pc.state_dict(),
               seen=torch.zeros_like(obj['seen']),checkpoints={},timings=[],rng=obj['rng'],warm_start=info['sha256'])
    record=dict(script=digest(Path(__file__)),source=str(original),sha256=info['sha256'],seed=cfg['seed'],
                rng='A36 saved GPU RNG',optimizer='reset',teacher=HASH,weights={})
    for arm in cfg['arms']:
        folder=dest/arm
        folder.mkdir()
        file=folder/'inherited.pt'
        torch.save(state,file)
        save(folder/'latest.json',dict(file=file.name,sha256=digest(file)))
        save(folder/'check0000.json',read(parent/'AS/check0036.json'))
        record['weights'][arm]=digest(file)
    save(dest/'warm_start.json',record)
    print('Ready for train44.py repair --arms CS DS --rounds 12 --check 6 --resume')

def verify():
    root=RUN/'repair'
    warm=read(root/'warm_start.json')
    source=torch.load(warm['source'],map_location='cpu',weights_only=True)
    report={}
    for arm in ('CS','DS'):
        folder=root/arm
        s=torch.load(folder/'inherited.pt',map_location='cpu',weights_only=True)
        assert digest(folder/'inherited.pt')==warm['weights'][arm]
        for key in ('model','critic'):
            assert all(torch.equal(v,source[key][k]) for k,v in s[key].items())
        assert torch.equal(s['rng'],source['rng']) and not s['pa']['state'] and not s['pc']['state']
        assert not s['seen'].sum()
        r=read(folder/'result.json')
        assert r['step']==12 and sum(r['samples'].values())==8192*24*12
        damaged=['E01','E06','A01','A23','B02']
        rates={i:{k:read(folder/f'check{i:04}.json')[k]['pass_rate'] for k in damaged} for i in [0,6,12]}
        report[arm]=dict(scores=r['checks'],damaged=rates,exposure=sum(r['samples'][k] for k in damaged)/sum(r['samples'].values()))
        print(arm,report[arm])
    save(root/'verified.json',report)

if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    verify() if '--verify' in sys.argv else setup()
