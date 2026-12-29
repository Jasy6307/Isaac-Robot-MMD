"""Publish a single actor without recording-specific state before opening holdout data."""
from pathlib import Path
import sys,json,time,torch
from src.motion_library import digest
from src.u41 import Actor
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
blind=root/'U41blind'
assert digest(blind/'seal.json')=='d9b355a07b5ada12813afed479ac1fd29de66eb752f37d4285fbfba67fd03784'
assert digest(blind/'manifest.json')=='541dcd8875b85b1d911e38272e48023b8e5778f27a44a062ad5eaeee860e2ad3'
p=root/sys.argv[1]
best=json.loads((p/'best.json').read_text())
source=p/best['path']
cp=torch.load(source,map_location='cpu',weights_only=True)
assert cp['manifest']==digest(root/'U41refs/manifest.json')
assert len(cp['keys'])==30 and all(k[0] in 'CS' for k in cp['keys'])
assert cp['metric']==best['metric']
model=Actor(cp['nobs'])
model.load_state_dict(cp['model'])
assert all(torch.isfinite(v).all() for v in model.parameters())
out=root/'U41'
out.mkdir(exist_ok=False)
file=out/'U4.1.pt'
torch.save({k:cp[k] for k in ('schema','model','nobs')},file)
record=dict(frozen=time.strftime('%Y-%m-%d %H:%M:%S'),source=str(source),candidate_sha256=digest(source),
    checkpoint=str(file),sha256=digest(file),step=cp['step'],manifest=cp['manifest'],
    source_code=digest(Path(__file__).parent/'src/u41.py'),blind_sha256=digest(blind/'manifest.json'),
    seal_sha256=digest(blind/'seal.json'),training=cp['args'])
(out/'freeze.json').write_text(json.dumps(record,indent=2),encoding='utf8')
print(record)
