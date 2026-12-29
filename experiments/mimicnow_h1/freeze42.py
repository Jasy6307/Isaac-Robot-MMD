"""Publish a single actor without recording-specific state before opening holdout data."""
from pathlib import Path
import sys,json,time,torch
from src.motion_library import digest
from src.u41 import Actor
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
blind=root/'U42blind'
assert digest(blind/'seal.json')=='e58ea6b5f61d2b9ee9e4b25975d2d1fcb9517a341ecf037810366673dba56b89'
assert digest(blind/'manifest.json')=='2f3a6452a1c3d7a48599cdb88bede4947c0e1d935c161e6e5079e510554413a8'
p=root/sys.argv[1]
best=json.loads((p/'best.json').read_text())
source=p/best['path']
cp=torch.load(source,map_location='cpu',weights_only=True)
folder=cp['args'].get('refs','U42refs')
assert folder in ('U42refs','U42smooth')
assert cp['manifest']==digest(root/folder/'manifest.json')
assert len(cp['keys'])==42 and all(k[0] in 'CSDN' for k in cp['keys'])
assert cp['metric']==best['metric']
assert cp['schema']=='u42.1'
lineage=[]
child=cp
path=source
while child['schema']=='u42.1':
    assert len(lineage)<8
    meta=json.loads((path.parent/'training.json').read_text(encoding='utf8'))
    assert all(child[k]==v for k,v in meta.items())
    assert child['keys']==cp['keys'] and path.parent.name==child['args']['run']
    assert child['manifest']==digest(root/child['args'].get('refs','U42refs')/'manifest.json')
    parent=root/child['args']['start']
    assert child['parent_sha256']==digest(parent)
    lineage.append(dict(source=str(path),step=child['step'],args=child['args'],sha256=digest(path),
                        manifest=child['manifest'],parent_sha256=child['parent_sha256']))
    path=parent
    child=torch.load(parent,map_location='cpu',weights_only=True)
assert child['schema']=='u41.1'
u41=torch.load(root/'U41/U4.1.pt',map_location='cpu',weights_only=True)
assert child['model'].keys()==u41['model'].keys()
assert all(torch.equal(v,u41['model'][k]) for k,v in child['model'].items())
assert json.loads((root/folder/'audit.json').read_text())['manifest']==cp['manifest']
repo=Path(__file__).resolve().parents[2]
files=[Path(__file__).resolve().parent/'src'/f for f in ('u42.py','u41.py','motion_library.py','kinematics.py','robot.py','spec.py')]
model=Actor(cp['nobs'])
model.load_state_dict(cp['model'])
assert all(torch.isfinite(v).all() for v in model.parameters())
out=root/'U42'
out.mkdir(exist_ok=False)
file=out/'U4.2.pt'
torch.save({k:cp[k] for k in ('schema','model','nobs')},file)
record=dict(frozen=time.strftime('%Y-%m-%d %H:%M:%S'),source=str(source),candidate_sha256=digest(source),refs_folder=folder,
    checkpoint=str(file),sha256=digest(file),step=cp['step'],manifest=cp['manifest'],
    inference_files={i.relative_to(repo).as_posix():digest(i) for i in files},blind_sha256=digest(blind/'manifest.json'),
    seal_sha256=digest(blind/'seal.json'),training=cp['args'],lineage=lineage[::-1],
    seed_actor_sha256=digest(root/'U41/U4.1.pt'))
(out/'freeze.json').write_text(json.dumps(record,indent=2),encoding='utf8')
print(record)
