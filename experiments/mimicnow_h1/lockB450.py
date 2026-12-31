"""Recover completed B checks only after the planned handoff to independent C."""
from bank44 import ROOT,HERE,read,save,digest,np
import torch
U=ROOT/'U450'
b=U/'B'
if __name__=='__main__':
    assert not (b/'result.json').exists()
    checks={}
    parent=read(ROOT/'U445/locked.json')['sha256']
    for n in range(48,241,48):
        path=b/f'policy{n:04}.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['step']==n and ck['size']=='B' and ck['parent']==parent
        rows=read(b/f'check{n:04}.json')
        assert len(rows)==327 and list(rows)==list(read(b/'meta.json'))
        rates=[r['pass_rate'] for r in rows.values()]
        checks[str(n)]=dict(total=sum(v>=.5 for v in rates),rate=float(np.mean(rates)),file=str(path),sha256=digest(path))
    pick=max(checks.values(),key=lambda a:(a['total'],a['rate']))
    assert pick['sha256']=='c224dada5e8f656db66a6db7536a0da64b4e09ce153c6d36692916887fb3db77'
    save(b/'result.json',dict(parent=parent,checks=checks,selected=pick,rounds=240,interrupted=True,last_logged=264))
    save(b/'locked.json',dict(**pick,script=digest(HERE/'train450.py'),selector=digest(HERE/'lockB450.py')))
    print(pick)
