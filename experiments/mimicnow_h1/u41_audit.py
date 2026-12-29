"""Read-only recheck of both versions of the 30 development motions and their QA results."""
from pathlib import Path
import numpy as np
import json,torch
from src.motion_library import digest,MotionLibrary,validate
from src.u4_check import audit
from src.u41 import table,obs,NA
from src.symmetry import Mirror
from src.robot import load

def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def check(repo):
    torch.set_num_threads(1)
    root=repo/'output/mimicnow_h1'
    new=root/'U41refs'
    old=root/'U4refs'
    manifest=read(new/'manifest.json')
    original=read(old/'manifest.json')
    summary=read(new/'comparison.json')
    assert digest(old/'manifest.json')==read(root/'U4eval/result.json')['refs_sha256']
    assert len(manifest)==30 and set(manifest)==set(original)==set(summary)
    lib=MotionLibrary(new/'library')
    mirror=Mirror(load())
    kept=[]
    changed=[]
    total=0
    feasible=0
    for k,m in manifest.items():
        f=new/(k+'.npz')
        prev=original[k]
        assert digest(f)==m['ref_hash'] and digest(old/f.name)==prev['ref_hash']
        for field in ('name','source','start','steps','input_hash','original'):
            assert m[field]==prev[field]
        if prev['qa']['warnings']:
            changed.append(k)
            assert digest(f)!=prev['ref_hash']
        else:
            kept.append(k)
            assert digest(f)==prev['ref_hash']
        a=dict(np.load(f))
        b=dict(np.load(old/f.name))
        assert np.array_equal(a['heights'],b['heights'])
        assert np.array_equal(a['x'][:,3:12],b['x'][:,3:12])
        x,c=lib.get(k)
        assert np.array_equal(x,a['x']) and np.array_equal(c,a['contact'])
        cc,qa=validate(x)
        assert np.array_equal(cc,c)
        assert x.shape==(m['steps']+61,80)
        assert qa['sole_min_m']>=-1e-5
        for field in ('wrist_rms_cm','root_shift_cm'):
            qa[field]=m['qa'][field]
        audit(a,qa)
        assert not qa['warnings'] and not qa['pairs']
        for field in ('slip_mps','id_feasible','sole_rms_cm','velocity_fraction','max_depth_mm'):
            assert np.isclose(m['qa'][field],qa[field],atol=1.e-6)
        total+=qa['id_frames']
        feasible+=int(a['id_ok'].sum())
        ref=torch.tensor(x)
        flipped=mirror('reference',ref)
        assert torch.equal(mirror('reference',flipped),ref)
        for poses in (x,flipped.numpy()):
            y=torch.tensor(table(poses))
            z=obs(y[:,80:155],y,torch.zeros(len(y),NA))
            assert z.shape==(len(y),218) and torch.isfinite(z).all()
            assert z[:,:75].abs().max()<2.e-5
    assert len(changed)==14 and len(kept)==16
    return dict(manifest=digest(new/'manifest.json'),original=digest(old/'manifest.json'),
                kept=kept,changed=changed,feasible=feasible,total=total,original_motion_windows_preserved=True,
                mirrored_observation_checks=60)
if __name__=='__main__':
    repo=Path(__file__).resolve().parents[2]
    result=check(repo)
    print(result)
    (repo/'output/mimicnow_h1/U41refs/audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
