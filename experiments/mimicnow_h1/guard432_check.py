"""CPU check of the archived 8-input ablation and the discontinuity between two clip bindings."""
import json
from pathlib import Path

import numpy as np
import torch

from accept432 import plan
from dance432_eval import ROOT, RUN, prepare
from dancefix_results import read, score
from src.robot import load
from src.u432 import U431, TWIST, UPPER, IDX, guard
from src.motion_library import digest


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    info, standard = plan(False)
    dance, bank = prepare('U431')
    joints = load()['joints']
    assert tuple(i for i,j in enumerate(joints) if j['name'].endswith('_forearm_twist_joint')) == TWIST
    assert dance['sha256'] == info['sha256']
    cp = Path(info['checkpoint'])
    wide, narrow = U431(cp, 'cpu'), U431(cp, 'cpu', narrow=True)
    lim = torch.tensor([j['limits'] for j in joints])
    scale = torch.tensor([j['effort']/j['kp'] for j in joints])
    folder = ROOT/'U43balance/features'
    source = read(folder/'result.json')
    out = dict(script=digest(Path(__file__)), archive=digest(folder/'result.json'),
               checkpoint=info['sha256'], dances={}, standards={})
    clock = torch.zeros(1, dtype=torch.long)
    for key,(meta,x,_) in bank.items():
        r = torch.from_numpy(x)
        assert guard(r)
        item = dict(max_twist_deg=float(r[:,[18+i for i in TWIST]].abs().rad2deg().max()))
        for name,net in [('twist',narrow),('fullUpper',wide)]:
            f = folder/f'{name}_{key}.pt'
            before = source['rows'][name][key]
            assert digest(f)==before['sha'] and before['source']==meta['hash']
            t = torch.load(f, map_location='cpu', weights_only=True)
            clock.zero_()
            actor = net.bind(r, clock)
            cmds = []
            for i,s in enumerate(t['s']):
                cmd = actor(s,r[i+1:i+2])
                cmds.append((cmd/scale*scale).clamp(lim[:,0],lim[:,1]))
                clock.add_(1)
            delta = float((torch.stack(cmds)-t['target']).abs().max())
            assert delta<5.e-5
            item[name] = dict(**score(x,t), max_error_rad=delta)
        out['dances'][key]=item
    # Synthetic constant forearm twist on either side, solely to probe the decision.
    # Both synthesized references see an identical measured first state and zero history.
    # Neither reference is saved to disk or passed to the simulator.
    clock.zero_()
    proof = read(ROOT/'U432std/result.json')['proof']
    for key,(_,x) in standard.items():
        r = torch.from_numpy(x)
        assert not guard(r)
        trace = ROOT/'U432std'/(key+'.pt')
        assert digest(trace)==proof[key]['trace_sha256']
        s = torch.load(trace, map_location='cpu', weights_only=True)['s'][0]
        dist=[]
        for j in TWIST:
            cmds=[]
            for a in (.999,1.001):
                f = r.clone()
                f[:,18+j]=np.deg2rad(a).item()
                f[:,49+j]=0.
                net = wide.bind(f,clock)
                assert net.active==(a>1)
                cmds.append(net(s,f[1:2]).clamp(lim[:,0],lim[:,1]))
            d = (cmds[0]-cmds[1])[0].abs().rad2deg()
            assert d[list(UPPER)].max()<.0021
            dist.append(float(d[IDX].max()))
        out['standards'][key] = dict(max_twist_deg=float(r[:,[18+i for i in TWIST]].abs().rad2deg().max()),
                                     max_boundary_delta_deg=dist)
    vals=np.array([r['max_boundary_delta_deg'] for r in out['standards'].values()])
    out['boundary']=dict(n=vals.size, median=float(np.median(vals)), p95=float(np.quantile(vals,.95)),
                         max_deg=float(vals.max()), max_key=list(standard)[vals.argmax()//2])
    print('Boundary sensitivity',out['boundary'])
    print('Native standard max',max(v['max_twist_deg'] for v in out['standards'].values()))
    for k,v in out['dances'].items():
        print(k,v['max_twist_deg'],[(v[t]['steps'],v[t]['passed'],v[t]['max_error_rad']) for t in ('twist','fullUpper')])
    with (RUN/'guard_check.json').open('x',encoding='utf8') as result:
        json.dump(out, result, allow_nan=False, indent=2)


if __name__ == '__main__':
    run()
