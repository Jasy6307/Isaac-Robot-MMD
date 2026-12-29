"""Recompute all development QA checks and prove the original time windows are unchanged."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from src.u42 import prepare
from src.u41 import Actor,NA,obs
from src.motion_library import digest,MotionLibrary,validate
from src.u4_check import audit

root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
dev=root/(sys.argv[1] if len(sys.argv)>1 else 'U42refs')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def verify():
    torch.set_num_threads(1)
    m=read(dev/'manifest.json')
    assert len(m)==42
    db=MotionLibrary(dev/'library')
    previous=read(root/'U41eval/result.json')['metrics']
    cp=torch.load(root/'U41/U4.1.pt',map_location='cpu',weights_only=True)
    a=Actor(cp['nobs'])
    a.load_state_dict(cp['model'])
    b=Actor(cp['nobs']+32)
    cp['model']['net.0.weight']=torch.nn.functional.pad(cp['model']['net.0.weight'],(0,32))
    b.load_state_dict(cp['model'])
    stats={}
    for k,r in m.items():
        old=root/('U41refs' if k[0] in 'CS' else 'U41blind')
        origin=read(old/(k+'.json'))
        for field in ['source','steps','start','input_hash','original']:
            assert origin[field]==r[field]
        f=dev/(k+'.npz')
        assert digest(f)==r['ref_hash']
        assert digest(old/f.name)==previous[k]['ref_hash']
        changed=(digest(f)!=previous[k]['ref_hash'])
        assert changed==(k in ['D01','D05','D06'])
        y=np.load(old/f.name)
        arr=dict(np.load(f))
        x,c=db.get(k)
        assert np.array_equal(x,arr['x']) and np.array_equal(arr['contact'],c)
        assert np.array_equal(y['heights'],arr['heights'])
        assert np.array_equal(y['x'][:,3:12],x[:,3:12])
        cc,qa=validate(x)
        assert qa['sole_min_m']>=-1e-5 and np.array_equal(c,cc)
        for field in ('wrist_rms_cm','root_shift_cm'):qa[field]=r['qa'][field]
        audit(arr,qa)
        assert not qa['warnings'] and not qa['pairs']
        for field in ('slip_mps','id_feasible','sole_rms_cm','velocity_fraction','max_depth_mm'):
            assert np.isclose(r['qa'][field],qa[field],atol=1e-6)
        feature,sole,brake=prepare(x)
        row=torch.tensor(feature)
        o=obs(row[:,80:155],row,torch.zeros(len(x),NA))
        err=float((a(o[:,:218])-b(o)).abs().max())
        assert err<1e-5
        stats[k]=dict(changed=changed,initial_prediction_error=err,brake=int(brake.sum()),
              feasible=int(arr['id_ok'].sum()),total=len(arr['id_ok']),slip=qa['slip_mps'])
    detail=dict(manifest=digest(dev/'manifest.json'),items=stats)
    (dev/'audit.json').write_text(json.dumps(detail,indent=2),encoding='utf8')
    print(len(m),sum(v['changed'] for v in stats.values()),'verified',max(v['initial_prediction_error'] for v in stats.values()))
if __name__=='__main__':
    with torch.no_grad():verify()
