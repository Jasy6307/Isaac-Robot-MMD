"""Lock the preselected rate and its large-batch validation before loading the test motions."""
import torch
from train442b import workspace
from learn442b import RUN,read,digest,no_replace,assess,select
from defaults442b import verified_profile
from bank44 import event

def lock():
    torch.set_num_threads(2)
    workspace()
    best=select()
    profile=verified_profile()
    assert best['lr']==profile['lr']
    full,proof=assess('full',profile['n'],best['lr'])
    assert digest(RUN/'full/cache/clips.json')==digest(RUN/best['job']/'cache/clips.json')
    meta=dict(selection=digest(RUN/'lr_choice.json'),profile=digest(RUN/'profile.json'),
              full=full,proof=proof,pilot=best)
    no_replace(RUN/'full_audit.json',meta)
    locked={tag:{key:item[key] for key in ('file','sha256')} for tag,item in [('pilot',best),('full',full)]}
    target=RUN/'locked.json'
    fresh=not target.exists()
    no_replace(target,locked)
    if fresh:event('note','locked','已固定试验与大并行第 36 轮权重，开始独立复验。')
    print('LOCKED',locked,'full',full['old'],full['new'],full['sps'],full['free_pct'])

if __name__=='__main__':lock()
