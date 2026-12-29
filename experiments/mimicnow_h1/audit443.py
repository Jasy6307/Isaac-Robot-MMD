"""CPU-only audit for eval443.py --out FOLDER. Never starts Isaac or trains."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit44 import CMD_TOL, initial_state, match, movie, score
from bank44 import Bank, HERE, digest, features, read, save
from eval443 import (CHECKPOINT, REVIEW, REPS, WIDTH, frozen, groups, historical,
                     load_plan, measured, pages, reference, require)
from src.kinematics import Kinematics
from src.robot import load
from src.u41 import NA, obs
from src.u44 import U44


def inspect_clip(folder, key, info, item, page, slot, origins, fk):
    path = folder/(key+'.npz')
    label = f'{key} page {page}, slot {slot}'
    require(item['page'] == page and item['slot'] == slot and item['ref_hash'] == info['ref_hash'],
            f'{label} reference or environment index')
    x = reference(info)
    rows = features(x)
    t, n = len(x)-1, item['movie']['steps']
    require(isinstance(n, int) and 1 <= n <= t, f'{label} movie steps')
    match(item['max_twist_deg'], np.rad2deg(np.abs(x[:, [33, 46]])).max(), f'{label} twist')
    shapes = dict(x=(n+1, 80), states=(n+1, 75), cmd=(n, 31), initial=(REPS, 75),
                  origins=(REPS, 3), roots=(t, REPS, 10), qerr=(t, REPS))
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in shapes}
    for name, expected in shapes.items():
        value = data[name]
        require(value.shape == expected and value.dtype == np.float32 and np.isfinite(value).all(),
                f'{label} invalid {name} shape, dtype or numeric data')
    require(np.array_equal(data['origins'], origins[slot::WIDTH]), f'{label} historical 16 origins')
    states = data['states']
    require(np.array_equal(states[0], data['initial'][0])
            and np.array_equal(states[1:, :10], data['roots'][:n, 0]), f'{label} first roots')
    require((data['qerr'] >= 0).all(), f'{label} negative absolute joint error')
    match(np.linalg.norm(data['roots'][:, :, 3:7], axis=2), np.ones((t, REPS)),
          f'{label} root quaternion norms', 2.e-4)
    reset_error = initial_state(data['initial'], np.tile(rows[0, 80:155], (REPS, 1)), f'{label} reset')
    x_error = match(data['x'], measured(states), f'{label} 80-column H1 trajectory')
    stats = score(key, info, x, data['roots'], data['qerr'], item)
    for name in ('terminated', 'xy_p95_m', 'last_xy_m', 'hold_mps'):
        require(item[name] == stats[name], f'{label} {name}')
    raw = dict(origins=data['origins'], states=states[:, None], qerr=data['qerr'])
    geometry = movie(path, 0, x, raw, stats, item['movie'], fk)
    # movie() indexes our per-clip slice. Publish the actual global env index.
    geometry['origin_index'] = slot
    missed = Counter(f for failures in stats['reasons'] for f in failures)
    result = dict(sha256=geometry['sha256'], name=info['name'], ref_hash=info['ref_hash'],
                  page=page, slot=slot, movie=geometry, reset_error=reset_error, x_error=x_error,
                  failure_counts=dict(missed), **stats)
    return result, (rows, states, data['cmd'])


def replay(actor, records):
    """Replay only measured transitions. Short clips drop out of the batch."""
    samples = list(records.values())
    lengths = torch.tensor([len(c) for _, _, c in samples])
    # A fall can happen in fewer than 60 steps. Keep full references for the
    # preview features and use independent offsets for the measured prefixes.
    bank = Bank(np.concatenate([a for a, _, _ in samples]), [len(a) for a, _, _ in samples], 'cpu')
    states = torch.from_numpy(np.concatenate([s for _, s, _ in samples]))
    cmds = torch.from_numpy(np.concatenate([c for _, _, c in samples]))
    offset = torch.cumsum(lengths, 0) - lengths
    reset = offset + torch.arange(len(samples))
    prev = torch.zeros(len(samples), NA)
    peaks = torch.zeros(len(samples))
    requests = 0
    for i in range(int(lengths.max())):
        ids = torch.where(lengths > i)[0]
        z = states[reset[ids] + i]
        a = actor(obs(z, bank(ids, i)[:, :348], prev[ids]))
        cmd, u = actor.command(a, prev[ids], bank(ids, i+1))
        prev[ids] = u
        delta = (cmd - cmds[offset[ids]+i]).abs().amax(1)
        peaks[ids] = torch.maximum(peaks[ids], delta)
        requests += len(ids)
    require(requests == len(cmds), 'Missed a measured command')
    errors = dict(zip(records, peaks.tolist()))
    for key, peak in errors.items():
        require(peak <= CMD_TOL, f'{key} CPU command replay mismatch {peak} rad')
    return errors


def comparison(pairs):
    """Pairs of (id, before, after). Majority includes a tie at 8/16."""
    if not pairs:
        return None
    before = np.array([a['pass_rate'] for _, a, b in pairs])
    after = np.array([b['pass_rate'] for _, a, b in pairs])
    return dict(count=len(pairs), before=float(before.mean()), after=float(after.mean()),
                delta=float((after-before).mean()),
                lost=[k for k, a, b in pairs if a['pass_rate'] >= .5 > b['pass_rate']],
                gained=[k for k, a, b in pairs if a['pass_rate'] < .5 <= b['pass_rate']],
                per_clip={k: dict(before=a['pass_rate'], after=b['pass_rate'],
                                  delta=b['pass_rate']-a['pass_rate'],
                                  completed_delta=b['completed']-a['completed'],
                                  q_delta_deg=b['q']-a['q'], xy_delta_m=b['xy']-a['xy'],
                                  changed_origins=sum(x != y for x, y in zip(a['outcomes'], b['outcomes'])))
                          for k, a, b in pairs})


def comparisons(items):
    historical_items = read(REVIEW/'full/summary.json')['items']
    pairs = [(k, old, items['old_'+k]) for k, old in historical_items.items() if 'old_'+k in items]
    out = {'U442b_to_old': comparison(pairs)}
    for first, second in (('old_', 'fix_'), ('raw_', 'new_')):
        paired = [(k[len(first):], v, items[second+k[len(first):]]) for k, v in items.items()
                  if k.startswith(first) and second + k[len(first):] in items]
        require(all(a['slot'] == b['slot'] for k, a, b in paired), 'Unmatched pair origins')
        out[first+'to_'+second.rstrip('_')] = comparison(paired)
    return {k: v for k, v in out.items() if v is not None}


@torch.inference_mode()
def audit(folder):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    protocol = frozen()
    refs, origins = historical()
    stamps = {k: digest(folder/(k+'.json')) for k in ('plan', 'summary')}
    plan = load_plan(folder/'plan.json', refs)
    summary = read(folder/'summary.json')
    batches = pages(plan, refs)
    items = summary['items']
    require(summary['plan'] == stamps['plan'] and all(summary[k] == v for k, v in protocol.items())
            and list(items) == list(plan) and summary['pages'] == len(batches), 'Acceptance protocol')
    require({f.stem for f in folder.glob('*.npz')} == set(plan), 'Movie file set')
    require(groups(items) == summary['groups'], 'Group summaries')
    actor, fk = U44(CHECKPOINT, 'cpu').actor, Kinematics(load())
    audits = {}
    for page, batch in enumerate(batches):
        records = {}
        for slot, key in batch.items():
            audits[key], records[key] = inspect_clip(folder, key, plan[key], items[key],
                                                     page, slot, origins, fk)
        errors = replay(actor, records)
        for key in records:
            audits[key]['command_error_rad'] = errors[key]
        print(f'PAGE {page+1}/{len(batches)} verified {len(audits)}/{len(items)} clips, '
              f'peak command error {max(errors.values()):.3g} rad', flush=True)
    aggregated = {}
    for group, sample in summary['groups'].items():
        values = [v for v in audits.values() if v['group'] == group]
        counts = Counter(reason for v in values for causes in v['reasons'] for reason in causes)
        aggregated[group] = dict(**sample, failure_counts=dict(counts))
    require(frozen() == protocol and all(digest(folder/(k+'.json')) == v for k, v in stamps.items()),
            'Acceptance files changed during audit')
    return dict(verified=True, **stamps, model=protocol['model'], script=digest(Path(__file__)),
                score_script=digest(HERE/'audit44.py'), clips=len(plan), repetitions=REPS,
                trajectories=REPS*len(plan), requests=sum(v['movie']['steps'] for v in audits.values()),
                max_command_error_rad=max(v['command_error_rad'] for v in audits.values()),
                definitions=dict(
                    pass_rate='Mean of per-motion pass fractions over 16 matched origins.',
                    majority='At least 8 of 16 passes, including ties. First is the first replica only.',
                    score='No termination, mean XY <= 0.15 m, P95 XY <= 0.30 m, mean joint error '
                          '<= 10 deg, last 60 steps mean XY speed <= 0.05 m/s, final XY <= 0.05 m.',
                    terminal='First z below min(reference z - 0.20 m, 0.70 m) counts as the last step.',
                    failures='Termination, tracking and finish counts may overlap. Finish only on complete runs.',
                    measured='x and states include reset. Poses, force and cmd start with transition 1. '
                             'All three stop after the first terminal transition. The longer roots/qerr '
                             'arrays include all 16 replicas. Post-terminal samples are excluded from scores.',
                    limits='First replica commands and link poses replayed from measured states. Other 15 '
                           'replicas scored using roots and recorded mean joint error. Force checked for '
                           'shape and finiteness only. No physics replay or statistical independence assumed.'),
                groups=aggregated, comparisons=comparisons(items), items={k: audits[k] for k in plan})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    target = parser.parse_args().out.resolve()
    result = audit(target)
    save(target/'audit.json', result)
    print('VERIFIED', result['trajectories'], 'trajectories,', result['requests'],
          'first-replica commands', target/'audit.json', flush=True)
