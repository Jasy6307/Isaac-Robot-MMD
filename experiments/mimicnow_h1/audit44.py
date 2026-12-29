"""CPU audit of U4.4 acceptance. No Kit or training, and no trial resimulation.

Regenerate inputs, replay the first replica from measured states, independently
score all replicas and tie the saved movie link transforms to the first replica.
Run after accept44 has closed the review with plan.json.
"""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from accept44 import inputs as expected_protocol
from bank44 import Bank, HASH, HERE, ROOT, RUN, digest, features, read, save, source
from src.kinematics import Kinematics
from src.robot import load
from src.spec import convert
from src.u41 import NA, obs
from src.u43 import U43
from src.u44 import U44


REVIEW = RUN / 'review'
GROUPS = {'old': 75, 'new': 12, 'blind': 16, 'test': 6}
REPS = 16
CMD_TOL = 5.e-5


def require(condition, label):
    if not condition:
        raise ValueError(str(label))


def match(actual, expected, label, atol=1.e-6, rtol=0.):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape, f'{label} shape {a.shape} vs {b.shape}')
    require(np.isfinite(a).all() and np.isfinite(b).all(), f'{label} non-finite')
    error = float(np.abs(a.astype(float)-b).max(initial=0.))
    require(np.allclose(a, b, rtol=rtol, atol=atol), f'{label} peak mismatch {error}')
    return error


def validate_plan(folder):
    path = folder/'plan.json'
    plan = read(path)
    protocol = expected_protocol()
    require(protocol == read(folder/'protocol.json') == {k: plan[k] for k in protocol},
            'Protocol, inputs or selection changed')
    require(plan['repetitions'] == REPS and len(set(plan['clips'])) == len(plan['clips']) == 6,
            'Expected 16 repetitions and six movie clips')
    tags = set(plan['files'])
    require(tags == {'U43', 'AS', 'BS', 'CS', 'DS', *plan['layouts']['size']} and len(tags) == 7
            and tags == set(plan['items']) and plan['best'] in plan['layouts']['size'], 'Policy set')
    require(plan['files']['U43']['sha256'] == HASH, 'Changed baseline')
    require(all(set(items) == set(plan['clips']) for items in plan['items'].values()), 'Movie set')
    return plan


def references(folder, plan):
    refs, meta = source('U44pilot', True)
    cache = folder/'cache'
    require(list(meta.items()) == list(read(cache/'clips.json').items()), 'Wrong cache order')
    require(Counter(m['group'] for m in meta.values()) == GROUPS and
            len({m['source'] for m in meta.values()}) == len(meta), 'Group counts or source overlap')
    bank = Bank.load(cache, 'cpu')
    require(bank.data.dtype == torch.float32 and bank.lengths.tolist() == [len(x)-1 for x in refs],
            'Packed lengths or dtype changed')
    for j, (key, x) in enumerate(zip(meta, refs)):
        require(len(x) == meta[key]['steps']+61 and (x[-61:] == x[-1]).all(), f'{key} final hold')
        packed = bank(j, torch.arange(len(x))).numpy()
        require(np.array_equal(packed, features(x)), f'{key} packed features differ from sealed reference')
    require(plan['names'] == {k: meta[k]['name'] for k in plan['clips']}, 'Movie names')
    twist = float(bank.data[:, [33, 46]].abs().rad2deg().amax())
    require(twist <= 1., 'Unexpected guarded reference')
    match(twist, plan['max_twist_deg'], 'Twist check')
    return bank, meta


def initial_state(actual, desired, label):
    # PhysX may choose the other sign of a unit quaternion at reset.
    a = actual.copy()
    flip = (a[:, 3:7] * desired[:, 3:7]).sum(-1) < 0
    a[flip, 3:7] *= -1
    return match(a, desired, label, atol=2.e-5)


def raw_data(path, bank, m, comparison):
    t = int(bank.lengths.max())
    n = m * REPS
    shapes = dict(initial=(n, 75), origins=(n, 3), states=(t+1, m, 75), cmd=(t, m, 31),
                  roots=(t, n, 10), qerr=(t, n))
    with np.load(path, allow_pickle=False) as f:
        raw = {k: f[k] for k in shapes}
    for k, shape in shapes.items():
        a = raw[k]
        require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all(),
                f'{path} invalid {k} shape, dtype or numeric data')
    require(len(np.unique(raw['origins'], axis=0)) == n, 'Duplicate environment origins')
    require(np.array_equal(raw['initial'][:m], raw['states'][0]), 'Initial state mismatch')
    require(np.array_equal(raw['states'][1:, :, :10], raw['roots'][:, :m]), 'First roots disagree')
    require((raw['qerr'] >= 0).all(), 'Negative absolute joint error')
    lengths = np.linalg.norm(raw['roots'][..., 3:7], axis=-1)
    match(lengths, np.ones_like(lengths), 'Recorded root quaternion norms', 2.e-4)
    expected = bank(torch.arange(n) % m, 0)[:, 80:155].numpy()
    errors = dict(initial_vs_ref=initial_state(raw['initial'], expected, 'Reference at reset'))
    if comparison:
        require(np.array_equal(raw['origins'], comparison['origins']), 'Unmatched environment origins')
        errors['initial_vs_U43'] = initial_state(raw['initial'], comparison['initial'], 'Paired reset')
    else:
        comparison.update({k: raw[k].copy() for k in ('initial', 'origins')})
        errors['initial_vs_U43'] = 0.
    return raw, errors


@torch.inference_mode()
def replay(actor, bank, raw):
    # Recreate unrestricted requests, before the physics layer clips targets to DOF limits.
    state = torch.from_numpy(raw['states'])
    m = state.shape[1]
    prev = state.new_zeros(m, NA)
    keys = torch.arange(m)
    row = bank(keys, 0)
    cmds, errors = [], []
    for i in range(len(state)-1):
        x = obs(state[i], row[:, :348], prev)
        row = bank(keys, bank.lengths.clamp_max(i+1))
        cmd, prev = actor.command(actor(x), prev, row)
        cmds.append(cmd)
        errors.append((state[i+1, :, 13:44] - row[:, 18:49]).abs().mean(-1).rad2deg())
    q_error = match(torch.stack(errors).numpy(), raw['qerr'][:, :m], 'First-group qerr',
                    atol=4.e-5, rtol=1.e-6)
    cmd_error = match(torch.stack(cmds).numpy(), raw['cmd'], 'CPU command replay', CMD_TOL)
    return dict(replay_rad=cmd_error, first_qerr_deg=q_error, requests=len(cmds)*m)


def score(key, info, x, roots, qerr, item):
    """Score one motion over all origins. x includes the reset row and final hold."""
    length = len(x)-1
    require(length == item['planned'] and item['reps'] == roots.shape[1] == REPS
            and all(item[f] == info[f] for f in ('name', 'group')), f'{key} metadata')
    root = roots[:length]
    q = qerr[:length]
    xy = np.linalg.norm(root[..., :2] - x[1:, None, :2], axis=-1)
    speed = np.linalg.norm(root[..., 7:9], axis=-1)
    stops = root[..., 2] < np.minimum(x[1:, None, 2] - np.float32(.20), np.float32(.70))
    passed, complete, counts, avg_q, avg_xy = [], [], [], [], []
    p95, end, holds, reasons = [], [], [], []
    for j in range(REPS):
        hits = np.flatnonzero(stops[:, j])
        terminated = bool(len(hits))
        n = int(hits[0])+1 if terminated else length
        counts.append(n)
        complete.append(not terminated)
        avg_q.append(float(q[:n, j].mean(dtype=np.float64)))
        avg_xy.append(float(xy[:n, j].mean(dtype=np.float64)))
        p95.append(float(np.quantile(xy[:n, j], .95)))
        end.append(float(xy[n-1, j]))
        holds.append(None if terminated else float(speed[-60:, j].mean()))
        fail = ['termination'] if terminated else []
        if avg_q[-1] > 10 or avg_xy[-1] > .15 or p95[-1] > .30:
            fail.append('tracking')
        if not terminated and (holds[-1] > .05 or end[-1] > .05):
            fail.append('finish')
        reasons.append(fail)
        passed.append(int(not fail))
    require(passed == item['outcomes'] and counts == item['durations']
            and bool(passed[0]) == item['at_origin'], f'{key} replicate outcomes or durations')
    summary = dict(steps=float(np.mean(counts)), completed=float(np.mean(complete)),
                   xy=float(np.mean(avg_xy)), q=float(np.mean(avg_q)), pass_rate=float(np.mean(passed)))
    for field, value in summary.items():
        match(value, item[field], f'{key} {field}', 2.e-6 if field == 'xy' else 1.e-8)
    return dict(**summary, group=info['group'], planned=length, first=bool(passed[0]),
                durations=counts, outcomes=passed, reasons=reasons, terminated=[not x for x in complete],
                q_deg=avg_q, xy_m=avg_xy, xy_p95_m=p95, last_xy_m=end, hold_mps=holds)


def link_errors(poses, names, states, fk):
    require(len(names) == len(set(names)) == 35 and set(names) == set(fk.names), 'Links')
    a = poses[:, [names.index(k) for k in fk.names]].astype(np.float64)
    require(a.shape == (len(states), 35, 7) and np.isfinite(a).all(), 'Invalid movie pose')
    require(np.abs(np.linalg.norm(a[..., 3:], axis=-1)-1.).max() < 2.e-4, 'Link quaternion norms')
    # USD uses XYZW, local H1 state uses WXYZ. Both world and body axes change.
    rotations = Rotation.from_quat(a[..., 3:].reshape(-1, 4)).as_matrix().reshape(*a.shape[:2], 3, 3)
    observed_p = convert(torch.from_numpy(a[..., :3])).numpy()
    observed_r = convert(torch.from_numpy(rotations), 'rotation').numpy()
    root_r = Rotation.from_quat(states[:, [4, 5, 6, 3]]).as_matrix()
    p, r, _, _ = fk(*(torch.as_tensor(t, dtype=torch.float64) for t in
                       (states[:, :3], root_r, states[:, 7:10], states[:, 10:13],
                        states[:, 13:44], states[:, 44:])))
    return dict(pelvis_m=match(observed_p[:, 0], states[:, :3], 'Movie pelvis translation', 2.e-5),
                pelvis_rotation=match(observed_r[:, 0], root_r, 'Movie pelvis basis', 2.e-5),
                links_m=match(observed_p, p.numpy(), 'Movie FK positions', 5.e-5),
                rotations=match(observed_r, r.numpy(), 'Movie FK rotations', 5.e-5))


def movie(path, j, x, raw, stats, movie_info, fk):
    n = stats['durations'][0]
    require(movie_info['steps'] == n and movie_info['passed'] == stats['first']
            and movie_info['planned'] == len(x)-1 and movie_info['fail'] == stats['reasons'][0]
            and digest(path) == movie_info['sha256'], f'{path} source, result or timing changed')
    states = raw['states'][1:n+1, j]
    xy = np.linalg.norm(states[:, :2] - x[1:n+1, :2], axis=-1)
    q = np.rad2deg(np.abs(states[:, 13:44]-x[1:n+1, 18:49]).mean(-1))
    with np.load(path, allow_pickle=False) as f:
        require(np.array_equal(raw['origins'][j], f['origin']), f'{path} origin')
        require(f['force'].shape == (n, 2) and np.isfinite(f['force']).all(), f'{path} feet')
        dx = match(f['xy'], xy, f'{path} XY', 2.e-6, 1.e-6)
        dq = match(f['q'], q, f'{path} joints', 4.e-5, 1.e-6)
        match(f['q'], raw['qerr'][:n, j], f'{path} raw q', 4.e-5, 1.e-6)
        match(f['height'], states[:, 2], f'{path} height')
        geometry = link_errors(f['poses'], f['names'].tolist(), states, fk)
    match(movie_info['q_deg'], stats['q_deg'][0], f'{path} mean q')
    match(movie_info['xy_m'], stats['xy_m'][0], f'{path} mean XY')
    return dict(**geometry, steps=n, origin_index=j, xy_error_m=dx, q_error_deg=dq,
                sha256=movie_info['sha256'])


def compare(items, base, reported):
    groups = {}
    for name, count in GROUPS.items():
        keys = [k for k, item in items.items() if item['group'] == name]
        require(len(keys) == count, name)
        group = dict(count=count)
        for label, passes in [('majority', lambda d: d['pass_rate'] >= .5), ('first', lambda d: d['first'])]:
            before = [k for k in keys if passes(base[k])]
            after = [k for k in keys if passes(items[k])]
            group[label] = dict(passed=after, before_count=len(before), passed_count=len(after),
                                rate=len(after)/count, lost=[k for k in before if k not in after],
                                gained=[k for k in after if k not in before])
        before, after = [np.array([data[k]['pass_rate'] for k in keys]) for data in (base, items)]
        delta = after-before
        ratio = float(np.mean([items[k]['steps']/items[k]['planned'] for k in keys]))
        group['macro'] = dict(rate=float(after.mean()), baseline=float(before.mean()),
                              delta=float(delta.mean()), positive_drop=float(np.maximum(-delta, 0).mean()),
                              positive_gain=float(np.maximum(delta, 0).mean()), step_fraction=ratio,
                              decreased=[k for k, d in zip(keys, delta) if d < 0],
                              increased=[k for k, d in zip(keys, delta) if d > 0])
        match(reported[name], group['macro']['rate'], name+' pass rate', 1.e-10)
        match(reported[name+'_steps'], ratio, name+' steps', 1.e-10)
        if name == 'old':
            match(reported['forgot'], group['macro']['positive_drop'], 'Forgetting', 1.e-10)
            require(reported['lost'] == group['majority']['lost'], 'Old majority regressions')
        groups[name] = group
    return groups


@torch.inference_mode()
def audit(folder=REVIEW):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    require(__debug__, 'Run without -O so upstream input integrity checks remain enabled')
    stamp = digest(folder/'plan.json')
    plan = validate_plan(folder)
    bank, meta = references(folder, plan)
    fk, m = Kinematics(load()), len(meta)
    compare_reset, runs = {}, {}
    keys = list(meta)
    baseline = None
    for tag in ['U43', *[t for t in plan['files'] if t != 'U43']]:
        target = folder/tag
        file = Path(plan['files'][tag]['file'])
        summary = read(target/'summary.json')
        require(summary['model'] == plan['files'][tag]['sha256'] == digest(file), f'{tag} checkpoint')
        require(digest(target/'raw.npz') == summary['raw'], f'{tag} raw trajectory changed')
        require(list(summary['items']) == keys, f'{tag} order')
        if tag != 'U43':
            cp = torch.load(file, map_location='cpu', weights_only=True)
            require(cp['method'] + cp['size'] == tag and cp['step'] == 36 and cp['parent'] == HASH,
                    f'{tag} checkpoint lineage')
            del cp
        actor = (U43 if tag == 'U43' else U44)(file, 'cpu').actor
        raw, errors = raw_data(target/'raw.npz', bank, m, compare_reset)
        errors.update(replay(actor, bank, raw))
        items, movies = {}, {}
        for j, key in enumerate(keys):
            x = bank(j, torch.arange(int(bank.lengths[j])+1))[:, :80].numpy()
            item = summary['items'][key]
            stats = score(key, meta[key], x, raw['roots'][:, j::m], raw['qerr'][:, j::m], item)
            items[key] = stats
            if key in plan['clips']:
                require(plan['items'][tag][key] == item['movie'], f'{tag} {key} edited plan')
                movies[key] = movie(target/(key+'.npz'), j, x, raw, stats, item['movie'], fk)
        if baseline is None:
            baseline = items
        groups = compare(items, baseline, summary['scores'])
        runs[tag] = dict(checkpoint=summary['model'], raw=summary['raw'], summary=digest(target/'summary.json'),
                         groups=groups, errors=errors, items=items, movies=movies)
        print(tag, 'max cmd %.3g rad' % errors['replay_rad'],
              ' '.join('%s %.2f%%' % (k, 100*g['macro']['rate']) for k, g in groups.items()), flush=True)
        del raw
    require(digest(folder/'plan.json') == stamp and validate_plan(folder) == plan, 'Review changed')
    return dict(verified=True, script=digest(Path(__file__)), plan=stamp, selected=plan['best'],
                policies=len(runs), clips=m, repetitions=REPS, trajectories=m*REPS*len(runs),
                checked_movies=sum(len(s['movies']) for s in runs.values()), references=meta,
                cache=digest(folder/'cache/meta.json'), eval_script=digest(HERE/'eval44.py'),
                definitions=dict(majority='At least 8 of 16, including ties.',
                                 first='First replica for this motion, env index j, not always world origin.',
                                 macro='Mean per-motion pass fraction. Positive drops and gains counted separately.',
                                 termination='First z below min(reference z - 0.20 m, 0.70 m), including that step.',
                                 score='Mean XY <= .15 m, P95 <= .30 m, mean q <= 10 deg, final 60 steps '
                                       'mean speed <= .05 m/s, last XY <= .05 m, no termination.',
                                 replay='CPU float32 raw commands from recorded states of the first 109 environments.',
                                 limitations='Other 15 replicas store roots and mean absolute joint error only. '
                                             'Movie forces checked for shape and finiteness only. No physics rerun.'),
                runs=runs)


if __name__ == '__main__':
    result = audit()
    save(REVIEW/'audit.json', result)
    print('VERIFIED', result['trajectories'], 'trajectories', result['checked_movies'], 'takes',
          REVIEW/'audit.json', flush=True)
