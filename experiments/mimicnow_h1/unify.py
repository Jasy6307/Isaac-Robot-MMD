"""Fit a single conditional policy by least-squares parameter distillation."""
from pathlib import Path
import json,torch,sys
from src.motion_library import MotionLibrary,digest
from src.unified import describe,Unified
from src.fusion_io import load_fusion
from src.d20_loop import Policy

root=Path(__file__).resolve().parents[2]/'output/mimicnow_h1'
torch.set_num_threads(2)
if len(sys.argv)!=2 or not sys.argv[1].isidentifier():
    raise SystemExit('Specify a fresh run identifier')
out=root/sys.argv[1]
out.mkdir(exist_ok=False)
lib=MotionLibrary(root/'stage_d_m01/library')
net=Policy(load_fusion(root/'fusion_v1/F1.pt','cpu'))
refs={k:torch.tensor(lib.get(k)[0]) for k in lib.clips}
X=torch.stack([describe(r) for r in refs.values()])
mobile=torch.tensor([k.startswith('M') for k in refs])
y=[]
for k in refs:
    if not k.startswith('M'):continue
    folder=root/(('night_c_' if k=='M1' else 'night_e_')+k+'_eval')
    path=folder/(k+'_support.pt')
    report=json.loads((folder/'result.json').read_text(encoding='utf8'))
    assert report['sha256']==digest(path) and report['metrics'][k]['passed']
    cp=torch.load(path,weights_only=True,map_location='cpu')
    assert cp['base']==digest(root/'fusion_v1/F1.pt')
    net.feedback.load_state_dict(cp['feedback'])
    y.append(torch.cat((cp['params'][0],torch.nn.utils.parameters_to_vector(net.feedback.parameters()).detach())))
Y=torch.stack(y)
gate=torch.linalg.lstsq(X,mobile.double()*3-1,driver='gelsd').solution
weights=torch.linalg.pinv(X[mobile])@Y.double()
error=(X[mobile]@weights-Y.double()).abs().max().item()
mix=(X@gate).clamp(0,1)
assert torch.equal(mix,mobile.double()) and error<1e-6,(mix,error)
path=out/'U1.pt'
torch.save(dict(base=net.base.state_dict(),preview=net.base.lookahead,gain=net.base.lateral_gain,
                gate=gate,weights=weights),path)
summary=dict(sha256=digest(path),rank=int(torch.linalg.matrix_rank(X[mobile])),error=error,
             mix=mix.tolist(),features=X.shape[1])
(out/'train.json').write_text(json.dumps(summary,indent=2))
(out/'dashboard.html').write_text('<meta charset=utf-8><h1>U1 · 共享控制器拟合完成</h1><p>22 条开发参考，8 组移动参数。独立物理验收另计。</p><pre>'+json.dumps(summary,indent=2)+'</pre>',encoding='utf8')
print(summary)
