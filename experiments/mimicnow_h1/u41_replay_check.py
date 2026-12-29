"""Replay the frozen actor on saved inputs and independently check scoring and origin data."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch,json
from src.u41 import U41
from src.motion_library import digest
from src.robot import load

repo=Path(__file__).resolve().parents[2]
root=repo/'output/mimicnow_h1'
out=root/'U41eval'
def read(p):return json.loads(p.read_text(encoding='utf8'))
frozen=read(root/'U41/freeze.json')
result=read(out/'result.json')
control=read(out/'controls.json')
cp=Path(result['checkpoint'])
assert digest(cp)==frozen['sha256']==result['sha256']==control['sha256']
assert digest(Path(__file__).parent/'src/u41.py')==frozen['source_code']
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
dev='cuda:0' if torch.cuda.is_available() else 'cpu'
actor=U41(cp,dev)
joints=load()['joints']
limits=torch.tensor([j['limits'] for j in joints],device=dev)
scale=torch.tensor([j['effort']/j['kp'] for j in joints],device=dev)

def verify(folder,trial,key,m,simulate):
    assert digest(folder/(key+'.npz'))==m['ref_hash']
    r=torch.tensor(np.load(folder/(key+'.npz'))['x'],device=dev)
    states=torch.load(trial/(key+'.pt'),map_location=dev,weights_only=True)
    n=m['steps']
    start=states['s'][0,0].cpu().numpy()
    a=r[0].cpu().numpy()
    np.testing.assert_allclose(start[:3],a[:3],atol=1e-5)
    np.testing.assert_allclose(start[7:],a[12:],atol=1e-5)
    np.testing.assert_allclose(Rotation.from_quat(start[[4,5,6,3]]).as_matrix(),a[3:12].reshape(3,3),atol=1e-5)
    assert torch.equal(states['s1'][:-1],states['s'][1:]) and n==len(states['target'])
    error=None
    if simulate:
        time=torch.zeros(1,dtype=torch.long,device=dev)
        act=actor.bind(r,time)
        predictions=[]
        for i,s in enumerate(states['s']):
            p=act(s,r[i+1:i+2])
            predictions.append((p/scale*scale).clamp(limits[:,0],limits[:,1]))
            time.add_(1)
        error=float((torch.stack(predictions)-states['target']).abs().max())
        if error>5e-5:raise ValueError((key,error))
    states=states['s1'][:,0].double().cpu().numpy()
    x=r[1:n+1].double().cpu().numpy()
    d=np.linalg.norm(states[:,:2]-x[:,:2],axis=1)
    q=np.abs(states[:,13:44]-x[:,18:49]).mean()*180/np.pi
    v=np.linalg.norm(states[-60:,7:9],axis=1).mean()
    fallen=states[:,2]<np.minimum(.70,x[:,2]-.20)
    ok=not fallen.any() and n==len(r)-1 and q<=10 and d.mean()<=.15 and np.quantile(d,.95)<=.30 and d[-1]<=.05 and v<=.05
    assert bool(fallen.any())==m['terminated'] and m['passed']==bool(ok)
    return dict(frames=n,target_max_error_rad=error,passed=bool(ok))

with torch.no_grad():
    records={}
    for tag,subset,ref,policy in (
        ('U41_repaired','', 'U41refs',True),('U41_new','', 'U41blind',True),
        ('U41_original','U41_original','U4refs',True),('U3_repaired','U3_repaired','U41refs',False),
        ('U3_new','U3_new','U41blind',False)):
        scores=control['metrics'][tag]
        keys=control['edited'] if subset in ('U41_original','U3_repaired') else sorted(scores)
        records[tag]={k:verify(root/ref,out/subset,k,scores[k],policy) for k in keys}
        print(tag,len(keys),'checked')
    errors=[v['target_max_error_rad'] for row in records.values() for v in row.values() if v['target_max_error_rad'] is not None]
    summary=dict(device=dev,sha256=digest(cp),trials=sum(map(len,records.values())),
        replayed=len(errors),max_error_rad=max(errors),details=records)
    (out/'replay_check.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('Frozen actor, max difference in radians',max(errors))
