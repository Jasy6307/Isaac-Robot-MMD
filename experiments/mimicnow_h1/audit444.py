"""Re-score U4.4.4 and replay its first-replica commands on CPU. No Kit."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from audit44 import CMD_TOL, initial_state, match
from audit443 import inspect_clip
from bank44 import Bank, HERE, ROOT, digest, read, save
from eval443 import MODEL, REPS, WIDTH, groups, historical, load_plan, pages, require
from src.kinematics import Kinematics
from src.robot import load
from src.u41 import NA

BASE = ROOT / 'U443'
EVAL = ROOT / 'U444/eval'
GUARDS = {
    'library/manifest.json': 'dc6c874473d47bdd66301e8288eae045246a806b591d7919b3abfc34252bfe91',
    'eval/plan.json': '91dc47d49601714866a28b43ea4754aa5805f2044945f1b5be4b2387e4c316a2',
    'eval/summary.json': '4d5b4ee53c24e246c65095904d0072c6b6dc3aee903ba9cb63b78885f6c692a7',
    'eval/audit.json': '590bd029f26cc4f00f90d0a2157fdd47752c8222e3235a385ad18978d7e23351',
}


def cohort():
    """Pin membership and reference identity independently of the new evaluation."""
    for path, stamp in GUARDS.items():
        require(digest(BASE/path) == stamp, f'U443 input changed: {path}')
    manifest = read(BASE/'library/manifest.json')
    baseline = read(BASE/'eval/audit.json')
    require(baseline['model'] == MODEL and baseline['verified'], 'Unverified baseline')
    keep = [k for k, m in manifest.items() if m['group'] == 'retained']
    pilot = [k for k, m in manifest.items() if m['pilot'] and m['group'] == 'train']
    require(len(keep) == 87 and len(pilot) == 24 and not set(keep).intersection(pilot), 'Cohorts')
    return dict(old=keep, fix=keep, raw=pilot, new=pilot), manifest, baseline


def checked_plan(folder):
    sets, _, baseline = cohort()
    original = read(BASE/'eval/plan.json')
    refs, origins = historical()
    plan = load_plan(folder/'plan.json', refs)
    require(set(plan) == {f'{p}_{k}' for p in sets for k in sets[p]}, 'Expected 87 + 24 matched pairs')
    for key, item in plan.items():
        require(item['ref_hash'] == original[key]['ref_hash'] == baseline['items'][key]['ref_hash'],
                f'Reference changed: {key}')
    return plan, pages(plan, refs), origins, baseline


def replay(actor, records, observation):
    """Batch by measured prefix length. Reference lookahead includes post-terminal ticks."""
    lengths = torch.tensor([len(cmd) for _, _, cmd in records.values()])
    bank = Bank(np.concatenate([r for r, _, _ in records.values()]),
                [len(r) for r, _, _ in records.values()], 'cpu')
    states = torch.from_numpy(np.concatenate([s for _, s, _ in records.values()]))
    commands = torch.from_numpy(np.concatenate([c for _, _, c in records.values()]))
    offset = lengths.cumsum(0) - lengths
    reset = offset + torch.arange(len(records))
    prev = torch.zeros(len(records), NA)
    peaks = torch.zeros(len(records))
    requests = 0
    for i in range(int(lengths.max())):
        ids = torch.where(lengths > i)[0]
        s, nxt = states[reset[ids]+i], bank(ids, i+1)
        x = observation(s, bank(ids, i)[:, :348], prev[ids])
        cmd, u = actor.command(actor(x), prev[ids], nxt)
        prev[ids] = u
        delta = (cmd - commands[offset[ids]+i]).abs().amax(1)
        peaks[ids] = torch.maximum(peaks[ids], delta)
        requests += len(ids)
    require(requests == len(commands), 'Incomplete command replay')
    errors = dict(zip(records, peaks.tolist()))
    for key, peak in errors.items():
        require(peak <= CMD_TOL, f'{key} CPU command replay mismatch {peak} rad')
    return errors


def paired_check(folder, key, old, item, record, lead):
    """Check matched resets and the original forearm PD preview independently of the new controller."""
    prior = BASE/'eval'/(key+'.npz')
    require(old['slot'] == item['slot'] and old['planned'] == item['planned']
            and digest(prior) == old['sha256'], f'{key} changed slot, length or baseline')
    with np.load(prior, allow_pickle=False) as before, np.load(folder/(key+'.npz'), allow_pickle=False) as after:
        require(np.array_equal(before['origins'], after['origins']), f'{key} origin mismatch')
        item['paired_reset_error'] = initial_state(after['initial'], before['initial'], f'{key} paired reset')
    rows, _, cmd = record
    targets = rows[1:len(cmd)+1, [33, 46]] + rows[1:len(cmd)+1, [64, 77]] * lead
    item['twist_pd_error_rad'] = match(cmd[:, [15, 28]], targets, f'{key} forearm target', 2.e-6)


@torch.inference_mode()
def audit(folder):
    from eval444 import frozen
    from src.u444 import U444, obs

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    protocol = frozen()
    stamps = {k: digest(folder/(k+'.json')) for k in ('plan', 'summary')}
    plan, batches, origins, baseline = checked_plan(folder)
    summary = read(folder/'summary.json')
    checkpoint = Path(protocol['checkpoint'])
    require(digest(checkpoint) == protocol['model'] and all(summary[k] == v for k, v in protocol.items()),
            'Checkpoint or protocol changed')
    items = summary['items']
    require(summary['plan'] == stamps['plan'] and summary['pages'] == len(batches)
            and list(items) == list(plan) and groups(items) == summary['groups'], 'Summary mismatch')
    require(summary['width'] == WIDTH and summary['repetitions'] == REPS and summary['physics_hz'] == 120
            and summary['control_hz'] == 30 and summary['hold_steps'] == 60, 'Clock or grid changed')
    require({f.stem for f in folder.glob('*.npz')} == set(plan), 'Movie file set')
    actor = U444(checkpoint, 'cpu').actor
    spec = load()
    fk = Kinematics(spec)
    lead = np.array([max(0., j['kd']/j['kp']-.013) for j in spec['joints']], np.float32)[[15, 28]]
    audits = {}
    for page, batch in enumerate(batches):
        records = {}
        for slot, key in batch.items():
            audits[key], records[key] = inspect_clip(folder, key, plan[key], items[key],
                                                     page, slot, origins, fk)
            paired_check(folder, key, baseline['items'][key], audits[key], records[key], lead)
        errors = replay(actor, records, obs)
        for key in records:
            audits[key]['command_error_rad'] = errors[key]
        print(f'PAGE {page+1}/{len(batches)} verified {len(audits)}/{len(items)} clips, '
              f'peak command error {max(errors.values()):.3g} rad', flush=True)
    aggregated = {}
    for group, sample in summary['groups'].items():
        counts = Counter(f for v in audits.values() if v['group'] == group for ff in v['reasons'] for f in ff)
        aggregated[group] = dict(**sample, failure_counts=dict(counts))
    require(frozen() == protocol and all(digest(folder/(k+'.json')) == v for k, v in stamps.items()),
            'Inputs changed during audit')
    return dict(verified=True, **stamps, model=protocol['model'], script=digest(Path(__file__)),
                score_script=digest(HERE/'audit44.py'), inspect_script=digest(HERE/'audit443.py'),
                baseline=GUARDS, clips=len(plan), repetitions=REPS, trajectories=REPS*len(plan),
                requests=sum(v['movie']['steps'] for v in audits.values()),
                max_command_error_rad=max(v['command_error_rad'] for v in audits.values()),
                max_twist_pd_error_rad=max(v['twist_pd_error_rad'] for v in audits.values()),
                max_paired_reset_error=max(v['paired_reset_error'] for v in audits.values()),
                definitions=dict(baseline['definitions'],
                                 twist_pd='First-replica commands q[15,28] against original PD preview.'),
                groups=aggregated, items={k: audits[k] for k in plan})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=EVAL)
    target = parser.parse_args().out.resolve()
    result = audit(target)
    save(target/'audit.json', result)
    print('VERIFIED', result['trajectories'], 'trajectories,', result['requests'],
          'commands, max error', result['max_command_error_rad'], 'PD', result['max_twist_pd_error_rad'],
          target/'audit.json', flush=True)
