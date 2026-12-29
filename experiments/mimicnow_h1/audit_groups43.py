"""Post-freeze diagnostics only. Keep all trials and separate reference edits from policy changes."""
import json
from pathlib import Path

import numpy as np
import torch
from src.motion_library import digest

root = Path(__file__).resolve().parents[2] / 'output/mimicnow_h1'
out = root / 'U43eval'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def summary(bank, keys):
    rows = [bank[k] for k in keys]
    return dict(count=len(keys), passed=[k for k in keys if bank[k]['passed']],
                active=sum(v['completed_active'] for v in rows), full=sum(not v['terminated'] for v in rows),
                active_steps=sum(min(v['active_steps'],v['steps']) for v in rows),
                active_planned=sum(v['active_steps'] for v in rows),
                hold_falls=[k for k in keys if bank[k]['terminated'] and bank[k]['completed_active']],
                measured=sum(v['steps'] for v in rows), planned=sum(v['planned'] for v in rows))

def inspect(m, k, folder):
    p = folder / (k+'.npz')
    assert digest(p) == m['ref_hash']
    with np.load(p) as z:
        ref=z['x'][1:]
    trace=torch.load(out/(k+'.pt'), map_location='cpu', weights_only=True)
    s=trace['s1'][:,0].numpy()
    a=m['active_steps']
    n=m['steps']
    assert len(s)==n and len(ref)==a+60
    d=np.linalg.norm(s[:,:2]-ref[:n,:2],axis=1)
    assert abs(float(d.mean())-m['xy_m'])<1e-5
    threshold=np.minimum(.7,ref[:n,2]-.20)
    assert np.array_equal(s[:,2]<threshold,trace['term'][:,0].numpy())
    # First 3 consecutive frames of >5 cm error. This is a diagnostic, not a pass rule.
    start=np.flatnonzero(np.convolve((d>.05).astype(int),np.ones(3,dtype=int),'valid')==3)
    return dict(first_3_over_5cm=int(start[0])+1 if start.size else None,
                step=n,active=a,hold_steps=max(0,n-a),terminated=m['terminated'],
                final_pelvis_m=float(s[-1,2]),limit_m=float(threshold[-1]),
                end_active_xy_m=float(d[a-1]) if n>=a else None,final_xy_m=float(d[-1]),
                peak_measured_error_m=float(d.max()),video_start=m['video_start'])

def reproducibility(keys, previous, base):
    """Different executions, unchanged policy and references. No substitution of earlier results."""
    result={}
    def first(x):
        steps=np.flatnonzero(x)
        return int(steps[0])+1 if steps.size else None
    for k in keys:
        a,b=[torch.load(d/(k+'.pt'),map_location='cpu',weights_only=True)
             for d in (root/'U42eval',out/'baseline')]
        n=min(len(a['s1']),len(b['s1']))
        assert previous[k]['ref_hash']==base[k]['ref_hash']
        ds=(a['s1'][:n,0]-b['s1'][:n,0]).numpy()
        u=(a['target'][:n,0]-b['target'][:n,0]).numpy()
        delta=np.linalg.norm(ds[:,:2],axis=1)
        result[k]=dict(initial_max=float((a['s'][0]-b['s'][0]).abs().max()),
                       first_action_max_rad=float(abs(u[0]).max()),
                       first_state_max=float(abs(ds[0]).max()),common_steps=n,
                       first_different_state=first((ds!=0).any(1)),
                       first_target_1e_5_rad=first(abs(u).max(1)>1.e-5),
                       first_xy_mm=first(delta>.001),first_xy_cm=first(delta>.01),
                       first_xy_5cm=first(delta>.05),max_xy_m=float(delta.max()),
                       end_of_action_xy_m=float(delta[previous[k]['active_steps']-1]) if n>=previous[k]['active_steps'] else None,
                       changed_pass=previous[k]['passed']!=base[k]['passed'])
    print('changed with identical inputs',[(k,m) for k,m in result.items() if m['changed_pass']])
    return result

def main():
    oldpath=root/'U42eval/result.json'
    old,before,now=[read(p) for p in (oldpath,out/'baseline.json',out/'result.json')]
    assert old['sha256']==before['sha256']==digest(root/'U42/U4.2.pt')
    assert now['sha256']==digest(root/'U43/U4.3.pt')
    previous,base,main=[v['metrics'] for v in (old,before,now)]
    assert base.keys()==main.keys() and len(base)==91
    assert all(m['ref_hash']==base[k]['ref_hash'] for k,m in main.items())
    changed=[k for k,m in previous.items() if m['ref_hash']!=base[k]['ref_hash']]
    same=[k for k in previous if k not in changed]
    assert len(same)==45 and len(changed)==9
    repeats=reproducibility(same,previous,base)
    new=read(root/'U43blind/checks.json')
    extra=read(root/'U43extra/checks.json')
    groups=dict(original=list(previous), same=same, repaired=changed, extra=list(extra), blind=list(new),
                clear=[k for k,v in new.items() if not v['warnings']],
                warnings=[k for k,v in new.items() if v['warnings']])
    for tag,fields in [('blind',new),('extra',extra)]:
        for name,condition in [('fast',lambda r:r['top_speed']>=1.8),('turn',lambda r:r['yaw_span']>=80),
                               ('back',lambda r:r['back_speed']<=-.4),('stop',lambda r:r['brake_0p5']>=1)]:
            groups[tag+'_'+name]=[k for k,v in fields.items() if condition(v)]
    results={}
    for name,keys in groups.items():
        result={k:summary(m,keys) for k,m in [('history',previous),('U42',base),('U43',main)] if all(i in m for i in keys)}
        result['ids']=keys
        results[name]=result
        print(name,len(keys),[(k,len(v['passed']),v['active'],v['full']) for k,v in result.items() if k!='ids'])
    failures={k:inspect(m,k,root/('U43blind' if k in new else 'U43extra' if k in extra else 'U43dev'))
              for k,m in main.items() if not m['passed']}
    (out/'groups.json').write_text(json.dumps(dict(history=digest(oldpath),U42=before['sha256'],U43=now['sha256'],
        subsets=results,failures=failures,repeated_U42=repeats),indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    main()
