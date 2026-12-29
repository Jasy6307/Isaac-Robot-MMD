"""Independent, CPU-only audit of the original H1 four-dance protocol.

Run after dance43 evaluation. --history-only checks archived U3 without writing
anything. Common spans stop at the shortest real trace, never at a video freeze.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from src.kinematics import Kinematics
from src.motion_library import digest, geometry
from src.robot import load
from src.spec import convert
from src.u3 import U3
from src.u42 import U42
from src.u43 import U43


ROOT = Path(__file__).resolve().parents[2] / 'output/mimicnow_h1'
REFS = ROOT / 'U3dance_v2'
HISTORY = ROOT / 'U3dance_eval'
KEYS = ('D01', 'D02', 'D03', 'D04')
FROZEN = {
    'U3': (U3, 'U3.pt', '7771f9705bc111c306f478f658617d6692ee3512a54418ab0a499384645202e8'),
    'U42': (U42, 'U4.2.pt', '0f8d7f61fdcf2a2b9b93c29b356bc3b6a7f663f25acadc84d487112f441ed72d'),
    'U43': (U43, 'U4.3.pt', '2670a9fd18a90883b92a74df6f0e24eaf12b6967cde26895278b2acde56fbb12'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def references():
    index = REFS / 'manifest.json'
    require(digest(index) == '31e9b136dcfe4f1008819341be718f06f4caeb0bd3f3d8e29b455e9644a26e09',
            'Original dance manifest changed')
    manifest = read(index)
    result = {}
    for key, start in zip(KEYS, [59, 45, 310, 30]):
        m = manifest[key]
        path = REFS / (key + '.npz')
        require(m['start'] == start and m['end'] == start + 120 and digest(path) == m['hash'], path)
        with np.load(path) as z:
            x = z['x']
        require(x.shape == (181, 80) and np.isfinite(x).all() and (x[120:] == x[120]).all(), path)
        result[key] = (m, x, geometry(x)[2])
    return result


def validate_trace(path, x, tr, actual, fk):
    n = len(actual)
    for key, shape in [('s', (75,)), ('s1', (75,)), ('contact', (4, 2, 3)),
                       ('sole', (2, 4, 3)), ('term', ()), ('target', (31,))]:
        value = tr[key]
        require(value.shape == (n, 1, *shape) and torch.isfinite(value).all(), f'{path} bad {key}')
    require(torch.equal(tr['s'][1:], tr['s1'][:-1]), f'{path} state discontinuity')
    q0 = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
    s0 = tr['s'][0, 0].numpy()
    if np.dot(s0[3:7], q0) < 0:
        q0 = -q0
    np.testing.assert_allclose(s0, np.r_[x[0, :3], q0, x[0, 12:]], atol=1e-5, rtol=0)
    s = tr['s1'][:, 0].numpy()
    term = tr['term'][:, 0].numpy()
    require(np.array_equal(term, s[:, 2] < .70) and not term[:-1].any() and
            (n == 180 or term[-1]), f'{path} incorrect termination')
    # Reconstruct every link from the raw 75-D state, independently of recorded link order.
    r = Rotation.from_quat(s[:, [4, 5, 6, 3]]).as_matrix()
    pos, rot, _, _ = fk(*(torch.as_tensor(v, dtype=torch.float64) for v in
                           (s[:, :3], r, s[:, 7:10], s[:, 10:13], s[:, 13:44], s[:, 44:])))
    observed = convert(torch.from_numpy(actual[..., :3])).numpy()
    observed_q = actual[..., 3:]
    np.testing.assert_allclose(np.linalg.norm(observed_q, axis=-1), 1, atol=1e-5, rtol=0)
    observed_r = Rotation.from_quat(observed_q.reshape(-1, 4)).as_matrix().reshape(rot.shape)
    observed_r = convert(torch.from_numpy(observed_r), 'rotation').numpy()
    soles = geometry(np.column_stack((s[:, :3], r.reshape(n, 9), s[:, 7:])))[2]
    delta = dict(link_m=float(np.abs(observed - pos.numpy()).max()),
                 rotation_entry=float(np.abs(observed_r - rot.numpy()).max()),
                 corner_m=float(np.abs(soles - tr['sole'][:, 0].numpy()).max()))
    require(max(delta.values()) < 2.e-5, f'{path} geometry mismatch {delta}')
    return delta


def replay(net, x, tr, limits, scale):
    clock = torch.zeros(1, dtype=torch.long)
    ref = torch.from_numpy(x)
    step = net.bind(ref, clock)
    targets = []
    for i, s in enumerate(tr['s']):
        cmd = step(s, ref[i+1:i+2])
        targets.append((cmd / scale * scale).clamp(limits[:, 0], limits[:, 1]))
        clock.add_(1)
    error = float((torch.stack(targets) - tr['target']).abs().max())
    require(error < 5.e-5, f'Policy replay failed: max error {error} rad')
    return error


def score(x, tr):
    s = tr['s1'][:, 0].numpy()
    n = len(s)
    terminated = bool(tr['term'][-1, 0])
    xy = np.linalg.norm(s[:, :2] - x[1:n+1, :2], axis=1)
    q = np.abs(np.rad2deg(s[:, 13:44] - x[1:n+1, 18:49]))
    speed = None if terminated else float(np.linalg.norm(s[-60:, 7:9], axis=1).mean())
    fail = []
    if terminated or n != 180:
        fail.append('termination')
    if q.mean() > 10 or xy.mean() > .15 or np.quantile(xy, .95) > .30:
        fail.append('tracking')
    if speed is not None and (speed > .05 or xy[-1] > .05):
        fail.append('finish')
    return dict(steps=n, planned=180, terminated=terminated, passed=not fail, fail=fail,
                active_done=n > 120 or (n == 120 and not terminated), active_steps=120,
                active_q_deg=float(q[:120].mean()), active_xy_m=float(xy[:120].mean()),
                q_deg=float(q.mean()), xy_m=float(xy.mean()), p95_m=float(np.quantile(xy, .95)),
                hold_mps=speed, last_xy_m=float(xy[-1]), last_z=float(s[-1, 2]))


def series(x, target, tr, n):
    # Each array has one entry per actual sample. Empty categories stay empty.
    s = tr['s1'][:n, 0].numpy()
    xy = np.linalg.norm(s[:, :2] - x[1:n+1, :2], axis=1)
    q = np.abs(np.rad2deg(s[:, 13:44] - x[1:n+1, 18:49]))
    sole = tr['sole'][:n, 0].numpy()
    force = tr['contact'][:n, 0, :, :, 2].mean(1).numpy()
    loaded = (force[:, :, None] > 5) & (sole[..., 2] < .01)
    slip = np.linalg.norm(np.diff(sole[..., :2], axis=0), axis=-1)[loaded[1:] & loaded[:-1]] * 30
    a = min(n, 120)
    z = target[1:a+1, ..., 2].min(-1)
    h = sole[:a, ..., 2].min(-1)
    swing = z > .03
    achieved = (h > .015) & (force[:a] < 5)
    v = np.linalg.norm(x[:n+1, 12:14], axis=-1)
    brake = np.flatnonzero(v[:-6] - v[6:] >= .2) + 6
    dv = np.linalg.norm(s[brake-1, 7:9] - x[brake, 12:14], axis=-1)
    return dict(q_deg=q.mean(1), xy_m=xy, slip_mps=slip,
                swing_ok=achieved[swing], swing_height_mae_m=abs(z-h)[swing],
                loaded_in_stance=(force[:a] > 5)[z < .005], brake_mps=dv,
                foot_xy_m=np.linalg.norm(sole[:a, ..., :2] - target[1:a+1, ..., :2], axis=-1))


def summarize(parts):
    raw = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    def mean(key):
        return float(raw[key].mean()) if raw[key].size else None
    return dict(steps=len(raw['xy_m']), q_deg=mean('q_deg'), xy_m=mean('xy_m'),
                p95_m=float(np.quantile(raw['xy_m'], .95)), slip_mps=mean('slip_mps'),
                slip_samples=raw['slip_mps'].size, swing_frames=raw['swing_ok'].size,
                cleared=int(raw['swing_ok'].sum()), clear_fraction=mean('swing_ok'),
                swing_height_mae_m=mean('swing_height_mae_m'), stance_frames=raw['loaded_in_stance'].size,
                loaded_fraction=mean('loaded_in_stance'), foot_xy_m=mean('foot_xy_m'),
                brake_mps=mean('brake_mps'), brake_frames=raw['brake_mps'].size)


def audit_run(folder, tag, refs, reverse=False, history=False):
    model, file, signature = FROZEN[tag]
    checkpoint = ROOT / tag / file
    source = folder / 'result.json'
    result = read(source)
    require(Path(result['checkpoint']).resolve() == checkpoint.resolve() and
            digest(checkpoint) == result['sha256'] == signature, f'{folder} wrong weights')
    if history:
        require(digest(source) == '1ec78f97ee88d955fdaf4013b6bbe079c21141e1905399c0aa74449682abe864',
                'Original U3 scores changed')
    else:
        plan = read(folder.parent / 'plan.json')
        require(plan == {key: result[key] for key in plan} and result['mode'] == folder.name,
                f'{folder} plan mismatch')
        require(plan['version'] == tag and plan['manifest'] == digest(REFS/'manifest.json') and
                plan['script'] == digest(Path(__file__).with_name('dance43_eval.py')) and
                plan['motion_hashes'] == {k: refs[k][0]['hash'] for k in KEYS} and
                plan['physics_hz'] == 120 and plan['control_hz'] == 30 and plan['min_height'] == .70 and
                plan['active_steps'] == 120 and plan['hold_steps'] == 60 and
                plan['modes'][folder.name] == list(KEYS[::-1] if reverse else KEYS) and
                result['poses'] == digest(folder/'actual.npz'), f'{folder} incorrect settings or hashes')
    robot = load()
    fk = Kinematics(robot)
    limits = torch.tensor([j['limits'] for j in robot['joints']])
    scale = torch.tensor([j['effort']/j['kp'] for j in robot['joints']])
    net = model(checkpoint, 'cpu')
    with np.load(folder / 'actual.npz') as bank:
        names = bank['names'].tolist()
        require(len(names) == len(set(names)) == 35 and set(names) == set(fk.names), folder)
        poses = bank['poses'][:, [names.index(k) for k in fk.names]]
    require(poses.shape == (len(poses), 35, 7) and np.isfinite(poses).all(), folder)
    metrics = result['metrics']
    keys = KEYS[::-1] if reverse else KEYS
    require(tuple(sorted(metrics, key=lambda k: metrics[k]['start'])) == keys, f'{folder} order mismatch')
    offset, items, traces = 0, {}, {}
    for key in keys:
        meta, x, target = refs[key]
        m = metrics[key]
        path = folder / (key + '.pt')
        if not history:
            require(m['trace'] == digest(path), f'{path} changed after scoring')
        require(m['name'] == meta['name'] and m['label'] == key and m['start'] == offset and
                m['ref_hash'] == meta['hash'] and 0 < m['steps'] <= 180, path)
        tr = torch.load(path, weights_only=True, map_location='cpu')
        end = offset + m['steps']
        geometry_error = validate_trace(path, x, tr, poses[offset:end], fk)
        command_error = replay(net, x, tr, limits, scale)
        calc = score(x, tr)
        for field, value in calc.items():
            if history and field in ('active_steps', 'active_done', 'last_xy_m', 'active_q_deg', 'active_xy_m'):
                continue
            valid = np.isclose(value, m[field], rtol=1e-6, atol=1e-7) if isinstance(value, float) else value == m[field]
            require(valid, f'{path} {field}: measured {value}, reported {m[field]}')
        items[key] = dict(**calc, geometry_error=geometry_error, replay_rad=command_error,
                          sha256=digest(path), first_force_N=tr['contact'][0, 0, 0, :, 2].tolist(),
                          measured=summarize([series(x, target, tr, m['steps'])]),
                          active=summarize([series(x, target, tr, min(m['steps'], 120))]))
        traces[key] = tr
        offset = end
    require(offset == len(poses), folder)
    passed = [k for k in KEYS if items[k]['passed']]
    dance = [k for k in KEYS if items[k]['active_done']]
    active = sum(min(120, items[k]['steps']) for k in KEYS)
    print(folder.relative_to(ROOT), [items[k]['steps'] for k in KEYS], 'action', active, '/480',
          'dance', len(dance), 'passed', len(passed), 'of 4', flush=True)
    return dict(checkpoint=signature, result=digest(source), actual=digest(folder/'actual.npz'),
                items=items, steps=offset, active_steps=active, passed=passed, active_done=dance), traces


def paired(refs, group):
    common = {k: min(len(v[k]['s1']) for v in group.values()) for k in KEYS}
    result = {}
    for span in ('active', 'measured'):
        out = {}
        for tag, traces in group.items():
            parts = {}
            for k, n in common.items():
                _, x, target = refs[k]
                parts[k] = series(x, target, traces[k], min(n, 120) if span == 'active' else n)
            out[tag] = dict(pooled=summarize(list(parts.values())),
                            items={k: summarize([p]) for k, p in parts.items()})
        result[span] = out
    return result


def compare_repeats(first, second):
    result = {}
    for key in KEYS:
        old, new = first[key], second[key]
        n = min(len(old['s1']), len(new['s1']))
        result[key] = dict(same_states=torch.equal(old['s1'], new['s1']),
                           same_contacts=torch.equal(old['contact'], new['contact']),
                           same_targets=torch.equal(old['target'], new['target']),
                           steps_delta=len(new['s1']) - len(old['s1']),
                           peak_xy_delta_m=float((old['s1'][:n, 0, :2] -
                                                  new['s1'][:n, 0, :2]).norm(dim=-1).max()))
    return result


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--history-only', action='store_true')
    ap.add_argument('--run', type=Path, default=ROOT/'U43dance')
    args = ap.parse_args()
    torch.set_num_threads(1)
    refs = references()
    old, prior = audit_run(HISTORY, 'U3', refs, history=True)
    if args.history_only:
        print('PASS historical U3')
        return
    report = dict(manifest=digest(REFS/'manifest.json'), script=digest(Path(__file__)),
                  runs={'history': {'U3': old}}, paired={}, repeatability={})
    for mode in ['main', 'reverse', 'clear']:
        traces = {}
        rows = {}
        for tag in FROZEN:
            rows[tag], traces[tag] = audit_run(args.run.resolve()/tag/mode, tag, refs, reverse=mode=='reverse')
        report['runs'][mode] = rows
        if mode == 'main':
            first = traces
            report['repeatability']['historical_U3_to_main'] = compare_repeats(prior, first['U3'])
        else:
            report['repeatability'][mode] = {tag: compare_repeats(first[tag], traces[tag]) for tag in traces}
        groups = dict(U3_U43={'U3': traces['U3'], 'U43': traces['U43']},
                      U42_U43={'U42': traces['U42'], 'U43': traces['U43']}, all=traces,
                      history_U43={'history': prior, 'U43': traces['U43']})
        report['paired'][mode] = {name: paired(refs, data) for name, data in groups.items()}
        for name in ('U3_U43', 'U42_U43'):
            stats = report['paired'][mode][name]['active']
            a, b = [v['pooled'] for v in stats.values()]
            print(mode, name, a['steps'], 'shared action frames',
                  'joints deg %.2f -> %.2f, XY cm %.2f -> %.2f' %
                  (a['q_deg'], b['q_deg'], a['xy_m']*100, b['xy_m']*100))
    path = args.run / 'audit.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print('PASS', path)


if __name__ == '__main__':
    main()
