"""Optional paired, inference-only force gate for an existing dance checkpoint."""
import json
from pathlib import Path

import numpy as np

from .motion import sha256
from .single_support import support_windows


def contact_metrics(forces, side, weight):
    """Ground-filtered normal force magnitudes in N, columns left then right."""
    f = np.asarray(forces)
    if (f.ndim != 2 or f.shape[1] != 2 or not len(f) or not np.isfinite(f).all()
            or (f < 0).any() or not np.isfinite(weight) or weight <= 0 or side not in (0, 1)):
        raise ValueError("Expected nonempty paired foot loads and positive body weight")
    stance, swing = f[:, side], f[:, 1-side]
    touching = swing >= 5
    unloaded = stance < 5
    return dict(samples=len(f), swing_contact=int(touching.sum()),
                support_off=int(unloaded.sum()), both_off=int((~touching & unloaded).sum()),
                strong_single=int((~touching & (stance >= weight*.5)).sum()),
                deficit=float(np.maximum(0, 1-stance/(.5*weight)).sum()))


def no_regression(before, after):
    return (before['samples'] == after['samples'] and
            after['strong_single'] >= before['strong_single'] and
            all(after[k] <= before[k] + 1e-7 for k in
                ('swing_contact', 'support_off', 'both_off', 'deficit')))


def read_forces(directory, motion, checkpoint, seed):
    reports = list(directory.glob('episode_*/metadata.json'))
    if len(reports) != 1:
        raise RuntimeError(f'Expected one episode in {directory}')
    meta = json.loads(reports[0].read_text(encoding='utf-8'))
    if (Path(meta['reference']).resolve() != motion.path or
            Path(meta['checkpoint']).resolve() != checkpoint or meta['seed'] != seed or
            meta['reference_variant'] != 'original' or not meta['play_mode'] or
            meta['control_hz'] != motion.fps or not np.isclose(meta['physics_dt'], 1/120)
            or 'ground-only' not in meta['contact_source']):
        raise ValueError(f'Incompatible contact evidence: {directory}')
    if meta['end_reason'] not in ('complete', 'time_limit_complete'):
        return None
    with np.load(reports[0].with_name('samples.npz')) as data:
        col = data['columns'].tolist()
        values = data['values']
    steps = np.rint(values[:, col.index('time_s')]*120).astype(int)
    if (len(steps) < round(120*(len(motion.delta)/motion.fps+2)) or
            not np.array_equal(steps, np.arange(1, len(steps)+1))):
        raise ValueError('Incomplete physics clock, including final hold')
    return values[:, [col.index(k+'_contact_N') for k in ('left','right')]]


def paired_replay(run, checker, trial, checkpoint, seeds):
    """Only the standard single-env play entry is run. No PPO or checkpoint writes."""
    from ...scripts.compare_dance_auto import ROOT
    checkpoint = checkpoint.resolve(strict=True)
    base = checker.motion
    robot = 'g1plus' if 'neck_pitch_joint' in base.names else 'g1'
    windows = support_windows(checker.desired, base.fps)
    paths = [base.path, trial.path, checkpoint]
    digests = {str(path): sha256(path) for path in paths}
    report = dict(input_sha256=digests, hz=120, threshold_N=5, weight_N=checker.dynamics.weight,
                  episodes=[], passed=False)
    if not windows:
        report['reason'] = 'no_single_support'
        return report
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected distinct replay seeds')
    improved = False
    for seed in seeds:
        entry = dict(seed=seed, windows=[])
        report['episodes'].append(entry)
        tracks = []
        for name, motion in [('before', base), ('after', trial)]:
            label = f'contact_{name}_{seed}'
            directory = run.directory/label
            run.python(label, ROOT/'source/train_workflow/g1_vmd_2_eval.py',
                       '--headless', '--no_stage', '--robot', robot, '--dance', 'balance_review',
                       '--motion_h5', motion.path, '--checkpoint', checkpoint,
                       '--play', '--auto_start', '--num_envs', 1, '--num_episodes', 1,
                       '--seed', seed, '--jump_diagnostics', '--jump_diagnostics_dir', directory,
                       '--perf_log_interval', 0, timeout=max(600, int(len(base.delta)/base.fps*6)))
            track = read_forces(directory, motion, checkpoint, seed)
            entry[name+'_complete'] = track is not None
            if track is None:
                report['reason'] = name+'_incomplete'
                return report
            tracks.append(track)
        for a, b, side in windows:
            # Physical samples begin at dt. Match the half-open reference interval.
            span = slice(max(0, round(a*120/base.fps)-1), round(b*120/base.fps)-1)
            old, new = [contact_metrics(f[span], side, checker.dynamics.weight) for f in tracks]
            improved |= new['swing_contact'] < old['swing_contact']
            entry['windows'].append(dict(start=a, end=b, support=('left','right')[side],
                                         before=old, after=new, passed=no_regression(old, new)))
    if any(sha256(p) != digests[str(p)] for p in paths):
        raise RuntimeError('Input changed during replay')
    report['passed'] = improved and all(w['passed'] for e in report['episodes'] for w in e['windows'])
    return report
