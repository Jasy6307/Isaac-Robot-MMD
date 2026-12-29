"""Publish a single actor without recording-specific state before opening holdout data."""
from pathlib import Path
import sys,json,time,torch
from src.motion_library import digest
from src.u41 import Actor
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
repo=Path(__file__).resolve().parents[2]
home=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
blind=root/'U43blind'
dev=root/'U43dev'
extra=root/'U43extra'
split=root/'U43split'
assert digest(blind/'seal.json')=='e69dbeb12de9dc77d84f62a491f8de919c8342caab3fba647416ca1f9aa1b864'
assert digest(blind/'manifest.json')=='8fd063bb2de57bec9bce436cac2109f380dc75745fd16390a785d0410bf19535'
assert digest(split/'correction.json')=='e4a2c347acd5b5c8bf683c82ea0518b3cf0593a8798a910bb1d778ef501d4a7a'
assert not (root/'U43eval').exists()
hashes=set()
for group,files in read(split/'unique.json').items():
    for f,h in files.items():
        assert digest(root/f)==h and h not in hashes
        hashes.add(h)
assert len(hashes)>=102
names=[]
raw=set()
for folder,count in [(dev,54),(extra,21),(blind,16)]:
    seal=read(folder/'seal.json')
    assert seal['plan']==digest(split/'plan.json')
    for f,key in [('manifest.json','manifest'),('checks.json','checks'),('library/library.json','library')]:
        assert digest(folder/f)==seal[key]
    for f,h in seal['inputs'].items():assert digest(home/f)==h
    for f,h in read(folder/'library/library.json')['files'].items():assert digest(folder/'library'/f)==h
    bank=read(folder/'manifest.json')
    assert list(bank)==seal['keys'] and len(bank)==count
    for k,m in bank.items():
        assert digest(folder/(k+'.npz'))==m['ref_hash']
        h=m['original']['sha256']
        assert h in hashes and h not in raw
        raw.add(h)
        if folder!=blind:
            assert not m['qa']['warnings'] and k[0] not in 'HK'
            names.append(k)
        else:assert k[0] in 'HK'
p=root/sys.argv[1]
best=json.loads((p/'best.json').read_text())
test=None
if '--known' in sys.argv:
    report=root/sys.argv[sys.argv.index('--known')+1]/'selection.json'
    test=read(report)
    assert test['script']==digest(home/'dev43.py') and all(k in names for k in test['checked'])
    assert best['path'] in test['models']
    for name,info in test['models'].items():
        assert info['model']==digest(p/name) and list(info['metrics'])==test['checked']
    best=max(test['models'].values(),key=lambda d:d['rank'])
    assert best['path']==test['selected']
    test=dict(report=str(report),sha256=digest(report))
source=p/best['path']
cp=torch.load(source,map_location='cpu',weights_only=True)
assert cp['seals']=={d.name:digest(d/'seal.json') for d in (dev,extra)}
assert cp['keys']==names and len(names)==75 and len(raw)==91
assert cp['plan']==digest(split/'plan.json')
assert cp['metric']==best['metric']
assert cp['schema']=='u43.1'
lineage=[]
child=cp
path=source
while child['schema']=='u43.1':
    assert len(lineage)<32
    meta=json.loads((path.parent/'training.json').read_text(encoding='utf8'))
    assert all(child[k]==v for k,v in meta.items())
    assert child['keys']==cp['keys'] and path.parent.name==child['args']['run']
    assert child['seals']==cp['seals'] and child['plan']==cp['plan']
    if child['args'].get('coach'):
        bank=root/child['args']['guide_bank']
        coach=child['coach']
        assert coach['recipe']==digest(home/'src/hint43.py') and coach['manifest']==digest(bank/'candidates.json')
        for key,ic in coach['selected'].items():
            assert key in names and digest(bank/(ic['candidate']+'.npz'))==ic['sha256']
    if child['args'].get('land'):
        assert child['landing_sha256']==digest(home/'src/landing43.py')
    if child['args'].get('pace') or child['args'].get('stop_guide'):
        assert child['pace_sha256']==digest(home/'src/pace43.py')
    parent=root/child['args']['start']
    assert child['parent_sha256']==digest(parent)
    lineage.append(dict(source=str(path),step=child['step'],args=child['args'],sha256=digest(path),
                        seals=child['seals'],entry_sha256=digest(path.parent/'entry.py'),parent_sha256=child['parent_sha256']))
    path=parent
    child=torch.load(parent,map_location='cpu',weights_only=True)
assert child['schema']=='u42.1'
seed=torch.load(root/'U42/U4.2.pt',map_location='cpu',weights_only=True)
assert child['model'].keys()==seed['model'].keys()
assert all(torch.equal(v,seed['model'][k]) for k,v in child['model'].items())
files=[home/'src'/f for f in ('u43.py','u42.py','u41.py','motion_library.py','kinematics.py','robot.py','spec.py','physx_env.py','lower_validation.py')]
model=Actor(cp['nobs'])
model.load_state_dict(cp['model'])
assert all(torch.isfinite(v).all() for v in model.parameters())
if '--verify-only' in sys.argv:
    print('lineage verified',len(lineage),len(names))
    sys.exit()
out=root/'U43'
out.mkdir(exist_ok=False)
file=out/'U4.3.pt'
torch.save({k:cp[k] for k in ('schema','model','nobs')},file)
record=dict(known_selection=test,frozen=time.strftime('%Y-%m-%d %H:%M:%S'),source=str(source),candidate_sha256=digest(source),refs_folder=dev.name,
    checkpoint=str(file),sha256=digest(file),step=cp['step'],manifest=digest(dev/'manifest.json'),extra=digest(extra/'manifest.json'),
    split={f.name:digest(f) for f in split.glob('*.json')},script=digest(home/'u43_eval.py'),
    inference_files={i.relative_to(repo).as_posix():digest(i) for i in files},blind_sha256=digest(blind/'manifest.json'),
    seal_sha256=digest(blind/'seal.json'),training=cp['args'],lineage=lineage[::-1],
    seed_actor_sha256=digest(root/'U42/U4.2.pt'))
(out/'freeze.json').write_text(json.dumps(record,indent=2),encoding='utf8')
print(record['sha256'],record['frozen'],record['source'])
