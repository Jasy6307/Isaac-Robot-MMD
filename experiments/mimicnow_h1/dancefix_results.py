"""CPU audit for repaired H1 dance references, plus paired pre/post comparisons.

All paired intervals use the same original song and frame range, truncated to
the shorter real execution. 'active' excludes the two-second hold. Never count
the frozen tail in a video. No scores prior to U43dance are included.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from dance43_audit import (
    FROZEN, KEYS, REFS, ROOT, audit_run, compare_repeats, paired, read, references,
    replay, require, score, series, summarize, validate_trace,
)
from src.kinematics import Kinematics
from src.motion_library import digest, geometry
from src.robot import load
from src.spec import convert

FIX = ROOT / 'U43danceFix'
BASE = ROOT / 'U43dance'
MODES = {'main': list(KEYS), 'reverse': list(KEYS[::-1]), 'clear': list(KEYS)}


def repaired_inputs(run):
    """Check the source identity and timeline, and tie saved video poses to the states."""
    inputs = run / 'inputs'
    mf = inputs / 'manifest.json'
    stamp = digest(mf)
    bank = read(mf)
    original = references()
    require(set(bank) == set(KEYS), 'Expected only D01 to D04')
    fk = Kinematics(load())
    refs = {}
    for key in KEYS:
        meta = bank[key]
        old = original[key][0]
        f = inputs / (key + '.npz')
        require(meta['original_hash'] == old['hash'] and digest(f) == meta['hash'], f'{key} lineage')
        require(all(meta[field] == old[field] for field in ('name', 'source', 'sha', 'start', 'end')),
                f'{key} source or window changed')
        with np.load(f) as z:
            x, pose, names, heights = z['x'], z['poses'], z['names'].tolist(), z['source_heights']
        require(x.shape == (181, 80) and x.dtype == np.float32 and np.isfinite(x).all() and
                (x[120:] == x[120]).all(), f'{key} invalid 120+60 reference')
        require(heights.shape == (121, 2) and np.isfinite(heights).all(), f'{key} source heights')
        require(len(names) == len(set(names)) == 35 and set(names) == set(fk.names) and
                pose.shape == (181, 35, 7) and np.isfinite(pose).all(), f'{key} invalid poses')
        ordered = pose[:, [names.index(n) for n in fk.names]]
        a = torch.from_numpy(x).double()
        mat = a[:, 3:12].reshape(-1, 3, 3)
        np.testing.assert_allclose(torch.linalg.det(mat).numpy(), 1., atol=1.e-5, rtol=0)
        p, r, _, _ = fk(a[:, :3], mat, a[:, 12:15], a[:, 15:18], a[:, 18:49], a[:, 49:])
        np.testing.assert_allclose(ordered[..., :3], convert(p, inverse=True).numpy(), atol=2e-5, rtol=0)
        quats = ordered[..., 3:]
        np.testing.assert_allclose(np.linalg.norm(quats, axis=-1), 1., atol=1.e-5, rtol=0)
        rot = Rotation.from_quat(quats.reshape(-1, 4)).as_matrix().reshape(r.shape)
        np.testing.assert_allclose(rot, convert(r, 'rotation', True).numpy(), atol=2e-5, rtol=0)
        refs[key] = (meta, x, geometry(x)[2])
    require(stamp == digest(mf), 'Reference manifest changed while loading')
    return refs, stamp


def prepare_plan(version, run=FIX):
    refs, stamp = repaired_inputs(run)
    checked=run/'reference_check.json'
    qa=read(checked)
    require(qa['passed'] and qa['inputs'][(run/'inputs/manifest.json').relative_to(ROOT.parents[1]).as_posix()]==stamp,
            'Complete the independent reference audit first')
    require(all(qa['clips'][k]['reference_sha256']==refs[k][0]['hash'] for k in KEYS),
            'Reference changed after quality checks')
    _, filename, sha = FROZEN[version]
    cp = ROOT / version / filename
    require(digest(cp) == sha, f'{version} frozen policy changed')
    for path, checksum in read(ROOT / 'U43/freeze.json')['inference_files'].items():
        require(digest(ROOT.parents[1] / path) == checksum, f'Inference dependency changed: {path}')
    for other in FROZEN:
        previous = run / other / 'plan.json'
        if previous.exists():
            require(read(previous)['manifest'] == stamp, 'Manifest differs across policy evaluations')
    plan = dict(version=version, checkpoint=str(cp), sha256=sha, manifest=stamp, reference_audit=digest(checked),
                original_manifest=digest(REFS/'manifest.json'),
                script=digest(Path(__file__).with_name('dancefix_eval.py')),
                motion_hashes={k: refs[k][0]['hash'] for k in KEYS},
                original_hashes={k: refs[k][0]['original_hash'] for k in KEYS},
                modes=MODES, physics_hz=120, control_hz=30, min_height=.70,
                active_steps=120, hold_steps=60)
    return plan, refs


def audit_fixed(run, plan, refs, mode):
    """Recompute scores, targets, transforms and contact diagnostics from measured states."""
    tag = plan['version']
    folder = run / tag / mode
    source = folder / 'result.json'
    result = read(source)
    require(plan == read(folder.parent/'plan.json') == {k: result[k] for k in plan} and
            result['mode'] == mode and result['poses'] == digest(folder/'actual.npz'), folder)
    robot = load()
    fk = Kinematics(robot)
    limits = torch.tensor([j['limits'] for j in robot['joints']])
    scale = torch.tensor([j['effort']/j['kp'] for j in robot['joints']])
    net = FROZEN[tag][0](Path(plan['checkpoint']), 'cpu')
    with np.load(folder/'actual.npz') as z:
        names = z['names'].tolist()
        require(len(names) == len(set(names)) == 35 and set(names) == set(fk.names), folder)
        poses = z['poses'][:, [names.index(k) for k in fk.names]]
    require(poses.shape == (len(poses), 35, 7) and np.isfinite(poses).all(), folder)
    metrics = result['metrics']
    require(set(metrics) == set(KEYS), folder)
    offset, items, traces = 0, {}, {}
    for key in MODES[mode]:
        meta, x, target = refs[key]
        m = metrics[key]
        path = folder / (key + '.pt')
        require(m['name'] == meta['name'] and m['label'] == key and m['start'] == offset and
                m['ref_hash'] == meta['hash'] and m['original_hash'] == meta['original_hash'] and
                0 < m['steps'] <= 180 and m['trace'] == digest(path), path)
        tr = torch.load(path, weights_only=True, map_location='cpu')
        end = offset + m['steps']
        geometry_error = validate_trace(path, x, tr, poses[offset:end], fk)
        command_error = replay(net, x, tr, limits, scale)
        calc = score(x, tr)
        for field, value in calc.items():
            valid = np.isclose(value, m[field], rtol=1e-6, atol=1e-7) if isinstance(value, float) else value == m[field]
            require(valid, f'{path} {field}: measured {value}, reported {m[field]}')
        items[key] = dict(**calc, geometry_error=geometry_error, replay_rad=command_error,
                          sha256=m['trace'], first_force_N=tr['contact'][0, 0, 0, :, 2].tolist(),
                          measured=summarize([series(x, target, tr, m['steps'])]),
                          active=summarize([series(x, target, tr, min(m['steps'], 120))]))
        traces[key] = tr
        offset = end
    require(offset == len(poses), folder)
    passed = [k for k in KEYS if items[k]['passed']]
    dance = [k for k in KEYS if items[k]['active_done']]
    active = sum(min(120, items[k]['steps']) for k in KEYS)
    print('fixed', tag, mode, [items[k]['steps'] for k in KEYS], 'action', active, '/480',
          'dance', len(dance), 'passed', len(passed), 'of 4', flush=True)
    return dict(checkpoint=plan['sha256'], result=digest(source), actual=result['poses'],
                items=items, steps=offset, active_steps=active, passed=passed, active_done=dance), traces


def aligned(before, after, original, fixed):
    """Hold the policy fixed. Report each trajectory against its own reference.

    Also compare both with the *same* pre-repair target for a fidelity check.
    Foot-frame and braking counts can change when the target is repaired.
    """
    lengths = {k: min(len(before[k]['s1']), len(after[k]['s1'])) for k in KEYS}
    out = {}
    for span in ('active', 'measured'):
        table = {}
        for label, targets, traces in [('original', original, before), ('fixed', fixed, after),
                                       ('fixed_vs_original', original, after)]:
            chunks = {}
            for k, n in lengths.items():
                _, x, soles = targets[k]
                chunks[k] = series(x, soles, traces[k], min(n, 120) if span == 'active' else n)
            table[label] = dict(pooled=summarize(list(chunks.values())),
                                items={k: summarize([v]) for k, v in chunks.items()})
        out[span] = table
    out['step_delta'] = {k: len(after[k]['s1']) - len(before[k]['s1']) for k in KEYS}
    return out


def target_changes(original, fixed):
    result = {}
    for key in KEYS:
        a, b = original[key][1][:121], fixed[key][1][:121]
        delta = np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
        result[key] = dict(start_xy_m=float(delta[0]), max_xy_m=float(delta.max()),
                           start_z_change_m=float(b[0, 2] - a[0, 2]),
                           max_z_m=float(abs(a[:, 2]-b[:, 2]).max()),
                           q_deg=float(abs(np.rad2deg(a[:, 18:49]-b[:, 18:49])).mean()))
    return result


@torch.no_grad()
def run_audit(run):
    torch.set_num_threads(1)
    original = references()
    baseline = read(BASE / 'audit.json')
    plans = {}
    for tag in FROZEN:
        plans[tag], fixed = prepare_plan(tag, run)
    report = dict(manifest=plans['U43']['manifest'], script=digest(Path(__file__)),
                  shared_audit=digest(Path(__file__).with_name('dance43_audit.py')),
                  original_manifest=digest(REFS/'manifest.json'), original_audit=digest(BASE/'audit.json'),
                  reference_changes=target_changes(original, fixed),
                  runs={}, paired={}, repeatability={}, before={}, changes={})
    for mode in MODES:
        traces, rows, previous, comparisons = {}, {}, {}, {}
        for tag in FROZEN:
            previous[tag], old = audit_run(BASE/tag/mode, tag, original, reverse=mode=='reverse')
            for field in ('checkpoint', 'result', 'actual'):
                require(previous[tag][field] == baseline['runs'][mode][tag][field],
                        f'{tag} {mode} original audit mismatch at {field}')
            rows[tag], traces[tag] = audit_fixed(run, plans[tag], fixed, mode)
            require(rows[tag]['checkpoint'] == previous[tag]['checkpoint'], f'{tag} changed policy')
            comparisons[tag] = aligned(old, traces[tag], original, fixed)
            a, b = [comparisons[tag]['active'][s]['pooled'] for s in ('original', 'fixed')]
            print(mode, tag, a['steps'], 'shared pre/post dance steps',
                  'joints %.2f -> %.2f deg; XY %.2f -> %.2f cm' %
                  (a['q_deg'], b['q_deg'], 100*a['xy_m'], 100*b['xy_m']))
        report['runs'][mode] = rows
        report['before'][mode] = previous
        report['changes'][mode] = comparisons
        if mode == 'main':
            first = traces
        else:
            report['repeatability'][mode] = {tag: compare_repeats(first[tag], traces[tag]) for tag in traces}
        groups = dict(U3_U43={'U3': traces['U3'], 'U43': traces['U43']},
                      U42_U43={'U42': traces['U42'], 'U43': traces['U43']}, all=traces)
        report['paired'][mode] = {name: paired(fixed, data) for name, data in groups.items()}
    require(report['manifest'] == digest(run/'inputs/manifest.json'), 'Manifest changed during audit')
    return report


if __name__ == '__main__':
    output = FIX / 'audit.json'
    result = run_audit(FIX)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print('PASS', output)
