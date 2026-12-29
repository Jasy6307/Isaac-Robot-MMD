"""Bundle the two timing controllers with the unchanged U2 base."""
from pathlib import Path
from src.motion_library import digest
import json,torch,sys
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
name=sys.argv[1]
assert len(sys.argv)==6
assert name.isidentifier()
base=root/'U2c/U2.pt'
assert digest(base)=='32e1302d4b2db9f41c0840ba8d2c5b2286eeed22c0c74c5331fe09723125a047'
cp=torch.load(base,weights_only=True,map_location='cpu')
cp['timing']={}
sources={}
for key,opt in zip(('hold0','hold1','knee0','knee1'),sys.argv[2:]):
    run,idx=opt.split(':')
    assert run.isidentifier()
    path=root/run/(key+'.pt')
    if not path.exists():path=root/run/(key[:-1]+'.pt')
    bank,fb=torch.load(path,weights_only=True,map_location='cpu')
    p=bank[int(idx)].clone()
    assert torch.isfinite(p).all() and torch.isfinite(fb).all()
    cp['timing'][key]=(p,fb.clone())
    sources[key]=[run,digest(path),int(idx)]
dest=root/name
dest.mkdir(exist_ok=False)
torch.save(cp,dest/'U3.pt')
info=dict(base=digest(base),sha256=digest(dest/'U3.pt'),sources=sources)
(dest/'train.json').write_text(json.dumps(info,indent=2))
print(info)
