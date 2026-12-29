"""CPU replay and paired audit of U43, U431 and U432 on U43danceFix.

The controller sees the measured state at k and the reference at k+1.
Only after its command is committed does it receive the four measured contact
samples for that interval. No simulated tail, lifted clearing step or padding
enters the scores. A passing audit verifies the evidence, not policy success.
"""
from pathlib import Path

import numpy as np
import torch
import yaml

from dance432_eval import BASELINE_SHA, FIX, FREEZE_SHA, HERE, ROOT, RUN, TAGS, network, prepare, save
from dancefix_results import (KEYS, MODES, audit_fixed, compare_repeats, paired, prepare_plan,
                              read, require, score, series, summarize, validate_trace)
from src.kinematics import Kinematics
from src.motion_library import digest
from src.robot import load


def controls(robot):
    j = robot['joints']
    return (torch.tensor([v['limits'] for v in j]),
            torch.tensor([v['effort']/v['kp'] for v in j]),
            torch.tensor([v['kd']/v['effort'] for v in j]))


def actuator_check(tr, parameters):
    _, scale, kd_ratio = parameters
    n = len(tr['s'])
    for field, shape in [('pd_ratio', (n, 1, 4, 31)), ('foot_pair', (n, 1, 4, 3))]:
        require(tr[field].shape == shape and torch.isfinite(tr[field]).all(), field)
    expected = (tr['target'] - tr['s'][..., 13:44]) / scale - kd_ratio * tr['s'][..., 44:]
    delta = float((expected - tr['pd_ratio'][:, :, 0]).abs().max())
    require(delta < 1.e-5, f'Inconsistent first-substep PD demand {delta}')
    return delta


def check_feedback(tag, tr, debug):
    if tag == 'U431':
        require(debug is None, 'Unexpected balance diagnostics in U431')
        return
    from src.balance432 import DEBUG
    require(debug is not None and debug['width'] == len(DEBUG), 'Invalid U432 debug schema')
    observed = tr['debug'][..., [DEBUG.index('left_N'), DEBUG.index('right_N')]]
    prior = torch.zeros_like(observed)
    prior[1:] = tr['contact'][:-1, ..., 2].mean(2).clamp_min(0.)
    torch.testing.assert_close(observed, prior, atol=5.e-5, rtol=1.e-6)
    debug.update(columns=list(DEBUG), max_previous_contact_error_N=float((observed-prior).abs().max()))


@torch.no_grad()
def replay(net, x, tr, parameters):
    limits, scale, _ = parameters
    clock = torch.zeros(1, dtype=torch.long)
    ref = torch.from_numpy(x)
    actor = net.bind(ref, clock)
    require(bool(actor.active), 'Expected the inference guard to be active')
    targets, diagnostics = [], []
    for i, s in enumerate(tr['s']):
        cmd = actor(s, ref[i+1:i+2])
        targets.append((cmd / scale * scale).clamp(limits[:, 0], limits[:, 1]))
        if actor.debug is not None:
            diagnostics.append(actor.debug.detach().clone())
        clock.add_(1)
        actor.observe(tr['contact'][i].clone())
    error = float((torch.stack(targets) - tr['target']).abs().max())
    require(error < 5.e-5, f'CPU replay mismatch {error} rad')
    if not diagnostics:
        require('debug' not in tr, 'Unexpected saved diagnostics')
        return error, None
    debug = tr['debug']
    recomputed = torch.stack(diagnostics)
    require(debug.ndim == 3 and debug.shape[:2] == (len(targets), 1)
            and debug.shape == recomputed.shape and torch.isfinite(debug).all(),
            'Invalid diagnostic tensor')
    # Diagnostic channels can have different units. Keep a separate error per column.
    torch.testing.assert_close(recomputed, debug, atol=5.e-5, rtol=5.e-5)
    return error, dict(width=debug.shape[-1],
                       replay_max_error=(debug - recomputed).abs().amax((0, 1)).tolist(),
                       mean=debug.double().mean((0, 1)).tolist(),
                       minimum=debug.amin((0, 1)).tolist(), maximum=debug.amax((0, 1)).tolist())


def audit_variant(folder, mode, plan, refs, robot):
    source = folder / 'result.json'
    result = read(source)
    require(plan == read(folder.parent / 'plan.json') == {k: result[k] for k in plan} and
            result['mode'] == mode and digest(folder/'actual.npz') == result['poses'], folder)
    tag = plan['version']
    net = network(tag, plan, 'cpu')
    parameters = controls(robot)
    fk = Kinematics(robot)
    with np.load(folder / 'actual.npz') as z:
        names = z['names'].tolist()
        require(len(names) == len(set(names)) == 35 and set(names) == set(fk.names), folder)
        poses = z['poses'][:, [names.index(n) for n in fk.names]]
    require(poses.shape == (len(poses), 35, 7) and np.isfinite(poses).all(), folder)
    require(list(result['metrics']) == MODES[mode], 'Incorrect evaluation order')
    offset, items, traces = 0, {}, {}
    for key in MODES[mode]:
        meta, x, soles = refs[key]
        m = result['metrics'][key]
        path = folder / (key + '.pt')
        require(m['name'] == meta['name'] and m['label'] == key and m['start'] == offset
                and m['ref_hash'] == meta['hash'] and m['original_hash'] == meta['original_hash']
                and 0 < m['steps'] <= 180 and m['trace'] == digest(path)
                and m['active'] is True and m['observed_steps'] == m['steps'], path)
        tr = torch.load(path, map_location='cpu', weights_only=True)
        end = offset + m['steps']
        geometry_error = validate_trace(path, x, tr, poses[offset:end], fk)
        ratio_error = actuator_check(tr, parameters)
        cmd_error, debug = replay(net, x, tr, parameters)
        check_feedback(tag, tr, debug)
        require(m['debug_width'] == (0 if debug is None else debug['width']), path)
        calc = score(x, tr)
        for field, value in calc.items():
            same = np.isclose(value, m[field], rtol=1.e-6, atol=1.e-7) if isinstance(value, float) else value == m[field]
            require(same, f'{path} {field} differs from measured trajectory')
        items[key] = dict(**calc, start=offset, ref_hash=m['ref_hash'],
                          geometry_error=geometry_error, replay_rad=cmd_error,
                          first_pd_error=ratio_error, debug=debug, guard_active=True, sha256=m['trace'],
                          first_force_N=tr['contact'][0, 0, 0, :, 2].tolist(),
                          measured=summarize([series(x, soles, tr, m['steps'])]),
                          active=summarize([series(x, soles, tr, min(m['steps'], 120))]))
        traces[key] = tr
        offset = end
    require(offset == len(poses), folder)
    passed = [k for k in KEYS if items[k]['passed']]
    dance = [k for k in KEYS if items[k]['active_done']]
    active = sum(min(120, items[k]['steps']) for k in KEYS)
    print('verified', tag, mode, [items[k]['steps'] for k in KEYS], 'active', active,
          '/480 completed', len(dance), 'passed', len(passed), '/4', flush=True)
    return dict(checkpoint=plan['sha256'], result=digest(source), actual=result['poses'],
                items=items, steps=offset, active_steps=active, passed=passed, active_done=dance), traces


def check_config(robot):
    cfg = HERE / 'configs/h1.yaml'
    settings = yaml.safe_load(cfg.read_text(encoding='utf8'))
    require([settings[k] for k in ('backend', 'physics_hz', 'control_hz', 'decimation', 'hold_steps')]
            == ['physx', 120, 30, 4, 60], 'Unexpected timing or physics backend')
    require((HERE / settings['asset']).resolve() == (ROOT.parents[1] / robot['asset']).resolve(),
            'Unexpected USD')
    for k, h in robot['sha256'].items():
        require(digest(ROOT.parents[1] / k) == h, k)
    return digest(cfg)


@torch.no_grad()
def run_audit():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    robot = load()
    config_sha = check_config(robot)
    old_plan, refs = prepare_plan('U43', FIX)
    plans = {v: prepare(v)[0] for v in TAGS}
    baseline = read(FIX / 'audit.json')
    report = dict(manifest=old_plan['manifest'], reference_audit=old_plan['reference_audit'],
                  motion_hashes=old_plan['motion_hashes'], original_manifest=old_plan['original_manifest'],
                  checkpoint=old_plan['sha256'], freeze=FREEZE_SHA, baseline_audit=BASELINE_SHA,
                  config=config_sha, script=digest(Path(__file__)),
                  inference_files={k: p['inference_files'] for k, p in plans.items()},
                  runs={}, paired={}, repeatability={})
    for mode in MODES:
        rows, traces = {}, {}
        rows['U43'], traces['U43'] = audit_fixed(FIX, old_plan, refs, mode)
        previous = baseline['runs'][mode]['U43']
        require(all(previous[f] == rows['U43'][f] for f in
                    ['checkpoint', 'result', 'actual', 'steps', 'active_steps', 'passed', 'active_done']),
                'U43 no longer matches the original audit')
        offset = 0
        for key in MODES[mode]:
            item = rows['U43']['items'][key]
            require(previous['items'][key]['sha256'] == item['sha256'], key)
            item.update(start=offset, ref_hash=refs[key][0]['hash'],
                        first_pd_error=actuator_check(traces['U43'][key], controls(robot)))
            offset += item['steps']
        for v, plan in plans.items():
            rows[v], traces[v] = audit_variant(RUN/v/mode, mode, plan, refs, robot)
            require(rows[v]['checkpoint'] == rows['U43']['checkpoint'], 'Different weights')
            for key in KEYS:
                require(torch.equal(traces['U43'][key]['s'][0], traces[v][key]['s'][0]),
                        f'{mode} {key} {v} different initial state')
        report['runs'][mode] = rows
        if mode == 'main':
            first = traces
        else:
            report['repeatability'][mode] = {v: compare_repeats(first[v], traces[v]) for v in traces}
        groups = {a+'_'+b: {a: traces[a], b: traces[b]}
                  for a, b in [('U43', 'U431'), ('U43', 'U432'), ('U431', 'U432')]}
        groups['all'] = traces
        report['paired'][mode] = {k: paired(refs, g) for k, g in groups.items()}
    for v, plan in plans.items():
        require(prepare(v)[0] == plan, f'{v} inputs changed during audit')
    require(config_sha == check_config(robot), 'Config changed during audit')
    return report


if __name__ == '__main__':
    evidence = run_audit()
    path = RUN / 'audit.json'
    save(path, evidence)
    print('PASS', path)
