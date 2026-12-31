"""Validate source membership, preview layout, cohorts, traces and exports."""
from eval473 import *
from movie444 import archives
from movie443 import MEDIA
from bank44 import features
from source473 import LIB,forbidden
from src.motion_library import geometry
from measure473 import tab
import torch
torch.set_num_threads(2)
assert __debug__
lock=read(U/'lock.json')
pool=read(U/'pool.json')
used=forbidden()
assert lock['screen']==digest(U/'pool.json')
table=[]
for k,v in lock['quality'].items():
    d=pool[k];r=d['row'];key='jump_'+k
    assert r['SHA256'] not in used and r['SHA256']==digest(LIB/r['BVH相对路径'])
    assert digest(U/'rt'/(k+'.npz'))==v['source']
    assert v['new']['issues']==[] and v['ref_hash']==digest(Path(v['path']))==lock['plan'][key]['ref_hash']
    with np.load(v['path']) as z:x=z['x'];air=z['flight']
    f=features(x)
    h=geometry(x)[2][...,2].min(-1)
    future=h[np.minimum(np.arange(len(x))+5,len(x)-1)]
    for block,a in [(f[:,221:223],h),(f[:,248:250],future)]:
        np.testing.assert_allclose(block,np.minimum(1.,40*a),atol=1e-5)
    gate=(h.min(1)<.01)&(future.min(1)>.015)&(x[:,14]>0)
    assert np.array_equal(air,h[:len(air)].min(1)>.01)
    table.append(dict(id=k,library=r['动作库'],source=r['编号'],family=d['family'],description=r['描述'],
        first=d['first'],last=d['last'],air_frames=int(air.sum()),peak_cm=100*v['peak'],gate_frames=int(gate[1:].sum()),
        iterations=v['steps'],old_failed=len(v['old']['failed']),new_failed=len(v['new']['failed']),
        residual_N=v['new']['force'],residual_Nm=v['new']['torque'],ballistic_mm=v['new']['ballistic'],
        collision_mm=v['new']['collision'],sha256=r['SHA256'],reference=v['ref_hash']))
assert len({v['sha256'] for v in table})==48
tab(U/'references.csv',table)
print('references',len(table),'with feed window',sum(t['gate_frames']>0 for t in table))
if '--refs' in sys.argv:sys.exit()
sensors=read(U/'sensors.json')
for arm in ARMS:
    folder=U/'final'/arm
    out,p,s,a,h=archives(folder/'eval')
    assert h==sensors['arms'][arm]['hashes'] and p==lock['plan']
    assert all(s[k]==v for k,v in protocol(folder).items())
    for k,v in p.items():
        assert digest(Path(v['path']))==v['ref_hash'] and digest(out/(k+'.npz'))==a['items'][k]['sha256']
for name,sha in read(U/'paired_stats.json')['hashes'].items():assert sha==digest(U/(name+'.csv'))
media=MEDIA/'Anon_H1_U473'
files=[U/j for j in ['lock.json','pool.json','sensors.json','paired_stats.json','references.csv','joints.csv']]
files.extend(Path(__file__).parent.glob('*473.py'))
files.extend([media/'index.html',media/'CMU.mp4',media/'100STYLE.mp4',media/'prior.mp4'])
files.extend(U/j/'audit.json' for j in ['render_100STYLE','render_CMU_full','render_prior'])
save(U/'release.json',dict(trajectories=4480,model=s['model'],implementation=s['implementation'],
                           hashes={str(j.resolve()):digest(j) for j in files}))
print('release verified')
