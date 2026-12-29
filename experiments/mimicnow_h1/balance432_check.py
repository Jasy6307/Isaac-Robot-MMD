"""Validate the balance branch on recorded states, keeping the measured trajectory fixed."""
import json
from pathlib import Path

import numpy as np
import torch

from balance43_com import extract, window, default
from dance432_eval import ROOT, RUN, FIX, prepare, network
from dancefix_results import read, require
from src.balance432 import DEFAULT
from src.motion_library import digest
from src.u432 import UPPER


def feedback(tr, x, planned, rows, model, base_model):
    clock = torch.zeros(1, dtype=torch.long)
    ref = torch.tensor(x, dtype=torch.float32)
    guarded = base_model.bind(ref, clock)
    ctl = model.bind(ref, clock)
    assert np.array_equal(ctl.plan[:, 6:8].numpy() > .5, planned)
    differences = []
    no_load = flight = 0
    max_com = max_v = 0.
    for i, s in enumerate(tr['s']):
        target = ref[i+1:i+2]
        cmd = ctl(s, target)
        delta = (cmd - guarded(s, target))[0]
        assert not delta[list(UPPER)].any() and not delta[[0,1,2,5,18]].any()
        if i == 0 or tr['contact'][i-1,0,:,:,2].mean(0).sum() <= 5.:
            no_load += 1
            assert not delta.any()
        if not (planned[i].any() and planned[i+1].any()):
            flight += 1
            assert not delta.any()
        for j, offset in enumerate((0, 13)):
            if not (planned[i,j] and planned[i+1,j]):
                assert not delta[8+offset:11+offset].any()
        differences.append(delta)
        debug = tr['debug'][i, 0].numpy()
        max_com = max(max_com, np.linalg.norm(rows[i]['com_m'][:2]-debug[2:4]))
        max_v = max(max_v, np.linalg.norm(rows[i]['v_com_mps'][:2]-debug[4:6]))
        clock.add_(1)
        ctl.observe(tr['contact'][i])
    assert max_com < 5.e-6 and max_v < 5.e-5
    d = torch.stack(differences).rad2deg().abs()
    return dict(steps=len(d), changed=int(d.any(1).sum()), max_abs_deg=float(d.max()),
                maxima_deg=d.amax(0).tolist(), disabled_for_flight=flight, no_measurement_or_load=no_load,
                max_com_check_m=max_com, max_velocity_check_mps=max_v)


@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    plan, refs = prepare('U432')
    proof = read(RUN/'audit.json')
    assert proof['inference_files']['U432'] == plan['inference_files']
    model, base = (network(tag, plan, 'cpu') for tag in ('U432','U431'))
    result = dict(audit=digest(RUN/'audit.json'), script=digest(Path(__file__)), gains=DEFAULT, clips={})
    for name, (m, x, _) in refs.items():
        planned = np.asarray(m['planned_stance'], dtype=bool)
        planned = np.pad(planned, ((0, len(x)-len(planned)), (0,0)), mode='edge')
        group = result['clips'][name] = {}
        for tag in ['U43','U431','U432']:
            folder = (FIX if tag == 'U43' else RUN)/tag/'main'
            item = read(folder/'result.json')['metrics'][name]
            pt = folder/(name+'.pt')
            assert digest(pt) == proof['runs']['main'][tag]['items'][name]['sha256']
            with np.load(folder/'actual.npz') as data:
                summary, _ = extract(pt, data['names'].tolist(), item, x.astype(float), planned, data['poses'])
            rows = summary.pop('rows')
            group[tag] = dict(**summary, first20=window(rows, 20), active=window(rows, min(120, item['steps'])))
            if tag == 'U432':
                tr = torch.load(pt, weights_only=True, map_location='cpu')
                group[tag]['corrections'] = feedback(tr, x, planned, rows, model, base)
            group[tag]['samples'] = [{k:r[k] for k in ('step','pelvis_m','pelvis_delta_cm','com_m','v_com_mps',
                'ref_com_m','ref_v_com_mps','fz_N','xcom_margin_cm','support','planned','sole_min_cm','ref_sole_min_cm')}
                for r in rows[1:]]
            w = group[tag]['active']
            print(name, tag, item['steps'], 'left miss', w['first_missed_L_2'], 'right miss', w['first_missed_R_2'],
                  'out', w['first_xcom_out_3'], '5cm', w['first_pelvis_5cm'], 'first20', round(group[tag]['first20']['means']['pelvis_xy_error_cm'], 3))
    require(digest(RUN/'audit.json')==result['audit'], 'Changed audit')
    with (RUN/'feedback_check.json').open('x', encoding='utf8') as out:
        json.dump(result, out, default=default, allow_nan=False, indent=2)


if __name__ == '__main__':
    audit()
