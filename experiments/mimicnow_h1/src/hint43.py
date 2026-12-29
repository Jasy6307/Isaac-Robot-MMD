"""Bounded, training-only auxiliary imitation of feasible braking step hints."""
import json
import numpy as np
import torch
from .u41 import IDX,NA
from .motion_library import digest

def table(folder,keys,refs,maxstep,mir,dataset):
    rows=json.loads((folder/'candidates.json').read_text(encoding='utf8'))
    half=len(refs)//2
    out=torch.zeros(len(refs),maxstep+1,NA+1)
    files={}
    for j,k in enumerate(keys):
        if not dataset[k]['qa'].get('warnings')==[]:raise ValueError('training inputs only')
        # Rank independent of the policy. Retain no path or motion lookup in the actor.
        candidates=[(v['risk'],k0,v) for k0,v in rows.items() if k0.split('_')[0]==k and
                    v['risk']<0 and v['feasible']>=.8 and v['shift']<=.10 and v['collision']<=1.]
        if not candidates:continue
        _,pick,v=min(candidates)
        f=folder/(pick+'.npz')
        with np.load(f) as a:
            # Approximate desired correction before the smoothing filter. Large corrections
            # outside the actor range are discarded by clipping the training signal.
            ctrl=a['guide'].clip(-3.25,3.25)
            t=a['t']
            assert np.isfinite(ctrl).all() and len(t)==len(ctrl)
            assert v['steps']==[len(refs[j])-61+int(t[0]),len(refs[j])-61+int(t[-1])]
            assert np.allclose(a['x'][:,3:12],refs[j][v['steps'][0]:v['steps'][1]+1,3:12])
        timeline=np.arange(len(refs[j]))-len(refs[j])+61
        index=np.clip(timeline-t[0],0,len(ctrl)-1)
        goal=torch.tensor(ctrl[index]).float()
        full=torch.zeros(len(goal),31)
        full[:,IDX]=goal
        reflected=(full[:,mir.order]*mir.signs)[:,IDX]
        # Supervise only native-speed observations and their mirrors. Concentrate
        # on the advancing foot. Leave late balance and timing to on-policy RL.
        w=torch.tensor(np.clip((timeline+17)/6,0,1)*np.clip((17-timeline)/15,0,1)).float()
        for dest,values in ((j,goal),(j+half,reflected)):
            out[dest,:len(w),0]=w
            out[dest,:len(w),1:]=values
        files[k]=dict(candidate=pick,sha256=digest(f),quality=v)
    assert files and out.isfinite().all()
    return out,files
