"""Compare direction, translation and late recovery over identical active time spans."""
from pathlib import Path
import json
import torch
import numpy as np
from src.motion_library import digest
from src.u42 import brake_mask
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
run=root/'U43eval'
def read(f):return json.loads(f.read_text(encoding='utf8'))
def measures(x,s,n):
    r=x[1:n+1]
    a=s[:n]
    w,i,j,k=a[:,3:7].T
    yaw=np.arctan2(2*(w*k+i*j),1-2*(j*j+k*k))
    diff=yaw-np.arctan2(r[:,6],r[:,3])
    heading=abs(np.rad2deg(np.arctan2(np.sin(diff),np.cos(diff))))
    ref=r[:,12:14]
    speed=np.linalg.norm(ref,axis=1)
    dv=a[:,7:9]-ref
    along=r[:,[3,6]]
    return dict(
        yaw_deg=heading,
        fast_dv_mps=np.linalg.norm(dv[speed>=1.8],axis=1),
        back_dv_mps=abs((dv*along).sum(1))[(ref*along).sum(1)<-.4],
        turn_deg=heading[abs(r[:,17])>=1.],
        brake_dv_mps=np.linalg.norm(dv[brake_mask(x)[1:n+1]],axis=1),
        xy_m=np.linalg.norm(r[:,:2]-a[:,:2],axis=1))
def summary(sets):
    out={}
    for key in sets[0]:
        z=np.concatenate([v[key] for v in sets])
        out[key]=dict(count=len(z),clips=sum(bool(len(v[key])) for v in sets),
                      mean=float(z.mean()) if len(z) else None,p95=float(np.quantile(z,.95)) if len(z) else None)
    return out
def main():
    result=read(run/'result.json')
    base=read(run/'baseline.json')
    assert result['sha256']==digest(root/'U43/U4.3.pt')
    out=dict(current=result['sha256'],baseline=base['sha256'])
    for name in ['dev','new','extra']:
        where=root/('U43'+('blind' if name=='new' else name))
        manifest=read(where/'manifest.json')
        assert digest(where/'manifest.json')==result[{'dev':'refs','extra':'extra','new':'blind'}[name]+'_sha256']
        a,b=[],[]
        total=0
        individual={}
        for key,m in manifest.items():
            f=where/(key+'.npz')
            assert digest(f)==result['metrics'][key]['ref_hash']==base['metrics'][key]['ref_hash']==m['ref_hash']
            with np.load(f) as d:x=d['x']
            traces=[torch.load(y/(key+'.pt'),weights_only=True,map_location='cpu')['s1'][:,0].numpy()
                    for y in (run/'baseline',run)]
            n=min(m['steps'],*map(len,traces))
            before,after=[measures(x,s,n) for s in traces]
            assert all(len(before[k])==len(after[k]) for k in before)
            a.append(before)
            b.append(after)
            total+=m['steps']
            individual[key]=dict(steps=n,planned=m['steps'],U42=summary([before]),U43=summary([after]))
        out[name]=dict(total=total,U42=summary(a),U43=summary(b),items=individual)
        print(name, 'paired/total',out[name]['U43']['xy_m']['count'],total,flush=True)
    (run/'direction.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':main()
