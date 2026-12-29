"""Fit a normalized radial basis hypernetwork from U1 and new PhysX elites."""
from pathlib import Path
import json,torch,argparse
from src.u2 import features,basis
from src.unified import describe
from src.motion_library import digest,MotionLibrary
from src.d20_loop import Policy
from src.fusion_io import load_fusion

p=argparse.ArgumentParser()
p.add_argument('--run',required=True)
p.add_argument('--g11',type=Path)
p.add_argument('--g12',type=Path)
args=p.parse_args()
if not args.run.isidentifier():p.error('new identifier required')
root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
torch.set_num_threads(2)
u1=root/'unified01/U1.pt'
assert digest(u1)==json.loads((u1.parent/'train.json').read_text())['sha256']
cp=torch.load(u1,map_location='cpu',weights_only=True)
net=Policy(load_fusion(root/'fusion_v1/F1.pt','cpu'))
fixed=[]
centers=[]
targets=[]
sources={}
for folder in ['stage_d_m01','U1_holdout_v1']:
    lib=MotionLibrary(root/folder/'library')
    for k in lib.clips:
        r=torch.tensor(lib.get(k)[0])
        if k[0] in 'LT':
            fixed.append(features(r))
            continue
        # Reflected pairs share one canonical target.
        if k in ('M5','G05','G06','G08'):continue
        if k in ('G11','G12'):
            path=getattr(args,k.lower())
            if path is None:
                files=(root/('u2_'+k.lower())).glob('elite_*.pt')
                path=min(files,key=lambda f:float(torch.load(f,weights_only=True,map_location='cpu')['cost'][0]))
            ck=torch.load(path,weights_only=True,map_location='cpu')
            assert ck['clip']==k
            net.feedback.load_state_dict(ck['feedback'])
            y=torch.cat((ck['params'][0],torch.nn.utils.parameters_to_vector(net.feedback.parameters()).detach())).double()
            sources[k]=dict(file=str(path),sha256=digest(path))
        else:
            y=describe(r)@cp['weights']
        targets.append(y)
        centers.append(features(r))
x=torch.stack(centers)
y=torch.stack(targets)
a=basis(x,x)
w=torch.linalg.solve(a,y)
err=float((a@w-y).abs().max())
assert err<1e-7
out=root/args.run
out.mkdir(exist_ok=False)
cp.update(weights=w,gate=torch.empty(0),centers=x,fixed=torch.stack(fixed))
torch.save(cp,out/'U2.pt')
summary=dict(sources=sources,centers=len(x),condition=float(torch.linalg.cond(a)),error=err,sha256=digest(out/'U2.pt'))
(out/'train.json').write_text(json.dumps(summary,indent=2))
print(summary)
