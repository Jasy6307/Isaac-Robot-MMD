"""Training augmentation only. Validate precomputed speed variants without accessing test poses."""
from pathlib import Path
import numpy as np,json
from src.pace43 import retime,brake_guide
from src.motion_library import validate,geometry,digest
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
def check():
    rows={}
    for group in ('U43dev','U43extra'):
        p=root/group
        for k,m in json.loads((p/'manifest.json').read_text(encoding='utf8')).items():
            f=p/(k+'.npz')
            assert digest(f)==m['ref_hash'] and k[0] in 'CSDNEPAB'
            with np.load(f) as d:x=d['x']
            before=geometry(x)[2][:-60,...,2].min((1,2))
            checks=[]
            for rate in [.70,.84,.94,1.06]:
                r=retime(x,rate)
                _,q=validate(r)
                z=geometry(r)[2][:-60,...,2].min((1,2))
                ref=np.interp(np.linspace(0,1,len(z)),np.linspace(0,1,len(before)),before)
                err=float(abs(z-ref).max())
                assert err<1e-6 and np.array_equal(x[-61:],r[-61:]) and q['velocity_fraction']<=1.00001
                guide=brake_guide(r)
                assert np.isfinite(guide).all() and guide[-1,4]==0
                checks.append(dict(requested=rate,rate=(len(x)-61)/(len(r)-61),sole_error=err,
                           velocity_fraction=q['velocity_fraction'],braking=float(guide[:,4].max())))
            rows[k]=checks
    assert len(rows)==75
    file=root/'U43perf/augmentation.json'
    info=dict(keys=len(rows),results=rows,algorithm=digest(Path(__file__).parent/'src/pace43.py'))
    file.write_text(json.dumps(info,indent=2),encoding='utf8')
    print(len(rows)*4,'training variants, maximum support curve error',max(r['sole_error'] for a in rows.values() for r in a))
if __name__=='__main__':check()
