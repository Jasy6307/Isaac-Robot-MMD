"""Independent collision and frozen-policy batch audit, outside benchmark timings."""
import torch
from .spec import convert
from .motion_library import MotionLibrary


@torch.no_grad()
def audit(loop, runs):
    e=loop.e
    colocated=e.initial.clone()
    colocated[1:2,:3]+=convert(e.origins[:1]-e.origins[1:2])
    e.reset(states=colocated)
    print('Overlap immediately after reset', e.robot.get_root_transforms()[:2,:3],e.origins[:2])
    e.sim.step(render=False)
    pos=e.robot.get_root_transforms()[:2,:3].clone()
    if (pos[0]-pos[1]).abs().max()>1e-4:
        raise ValueError(f'Incorrect overlap setup {pos}')
    for _ in range(15):
        t=e.advance(e.state(),torch.zeros_like(e.previous),100)
    mass=sum(v['mass'] for v in e.data['bodies'].values())
    loads=t['contact'][:2].mean(1).sum(1)/(mass*9.81)
    if not ((loads>.8)&(loads<1.2)).all():
        raise ValueError(f'Overlapping clone load {loads}')

    clips=MotionLibrary(runs/'stage_d_m01/library').clips
    if len(clips)>e.count:
        raise ValueError('Audit requires one environment per library clip')
    keys=list(clips)
    dev=e.device
    offsets=torch.tensor([c['offset'] for c in clips.values()],device=dev)
    ends=torch.tensor([c['frames']-1 for c in clips.values()],device=dev)
    ids=e.ids.long()%len(keys)
    start=offsets[ids]
    end=ends[ids]
    init=e.initial.clone()
    init[:,13:44]=loop.bank[start,18:49]
    e.reset(states=init)
    active=torch.ones_like(e.done)
    reached=torch.zeros_like(end)
    fell=torch.zeros_like(active)
    for j in range(1,int(ends.max())+1):
        s=e.state()
        ref=loop.bank[start+end.clamp_max(j)]
        future=loop.bank[start+(end.clamp_max(j+loop.actor.base.lookahead))]
        a=loop.actor.base(s,ref,future)
        a[~active]=0
        row=e.advance(s,a,end)
        if not torch.isfinite(row['s1']).all():
            raise ValueError('Non-finite batch evaluation')
        stop=active&e.done
        reached[stop]=j
        fell[stop]=row['term'][stop]
        active[stop]=False
        if not active.any():
            break
        if stop.any():
            e.reset(e.ids[stop])
    if active.any() or ((~fell)&(reached!=end)).any() or (reached<1).any():
        raise ValueError('Invalid episode boundaries')
    return dict(overlap_load=loads.tolist(),episodes=e.count,
                clips={k:dict(steps=int(ends[i]),min_steps=int(reached[ids==i].min()),
                              max_steps=int(reached[ids==i].max()),falls=int(fell[ids==i].sum()),
                              count=int((ids==i).sum())) for i,k in enumerate(keys)})
