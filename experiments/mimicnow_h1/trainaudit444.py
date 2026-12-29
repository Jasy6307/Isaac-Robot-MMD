"""Read-only CPU verification of a complete U4.4.4 training run, then publish its audit."""
from argparse import ArgumentParser, Namespace
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from bank44 import HERE, ROOT, digest, read, save
from bank444 import GROUPS, OUT, load
from eval443 import CHECKPOINT, MODEL, require
from src.u444 import NOBS, TWIST, initialize, obs
from train444 import U, protocol

PHASES = ('native', 'tail', 'hold')


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]


def dashboard(job, checks, count):
    """Check the run-specific rows. Later jobs may append rows to the shared board."""
    events = [r for r in lines(U/'events.jsonl') if r['run'] == job and ('reward' in r or 'gate' in r)]
    training = [r for r in events if 'reward' in r]
    scoring = [r for r in events if 'gate' in r]
    require([r['step'] for r in training] == list(range(1, count+1)) and
            [r['step'] for r in scoring] == checks, 'Missing or out-of-order dashboard events')
    page = (U/'dashboard.html').read_text(encoding='utf8')
    matches = re.findall(r'<tr( class=pass)?><td>'+re.escape(job)+r'</td>(.*?)</tr>', page)
    cells = [(bool(css), re.findall('<td>(.*?)</td>', raw)) for css, raw in matches]
    expected = []
    for r in reversed(scoring):
        fields = [r['step'], r['old'], f"{r['forgot']:.2%}", r['fix'], r['new'], r['base'],
                  r['tilt'], r['twist'], '✓' if r['gate'] else '—']
        expected.append((r['gate'], list(map(str, fields))))
    for r in reversed(training):
        fields = [r['step'], *r['samples'], f"{r['gain']:.2f}", f"{r['reward']:.3f}", f"{r['kl']:.4f}",
                  f"{r['lr']:.7f}", f"{r['sec']:.2f}"]
        expected.append((False, list(map(str, fields))))
    require(cells == expected, 'Dashboard table differs from recorded events')
    snapshot = json.dumps(events, sort_keys=True, allow_nan=False).encode()
    return training, {r['step']: r for r in scoring}, hashlib.sha256(snapshot).hexdigest()


def expected_resets(step, meta, history, baseline, resume=False):
    """Reconstruct the motion priorities at each full-scene reset."""
    if resume:
        mass = [.20, .56, .01, .01, .01, .21]
    elif step <= 4:
        mass = [.55, 0, .45, 0, 0, 0]
    elif step <= 12:
        mass = [.34, .20, .08, .20, .18, 0]
    elif step <= 24:
        mass = [.28, .35, .03, .05, .04, .25]
    else:
        mass = [.26, .42, .01, .02, .01, .28]
    result = {}
    for group, target in zip(GROUPS, mass):
        weight = {}
        for key, m in meta.items():
            if group != m['group']:
                continue
            w = 1. + int(key in ['old_A01', 'old_R09'])
            if resume or (step > 12 and key in history):
                item = history[key]
                if group == 'old':
                    w += 6*max(0., baseline[key]['pass_rate']-item['pass_rate'])
                elif resume:
                    w += (1-item['pass_rate'])*(4+1.5*item['steps']/item['planned'])
                else:
                    w += (1-item['pass_rate'])*(.4+2.6*item['steps']/item['planned'])
            weight[key] = w
        total = sum(weight.values())
        result.update({k: target*w/total for k, w in weight.items()})
    return result


def validate_samples(folder, args, meta, result, training, check_steps, baseline, resume_history=None):
    coverage = lines(folder/'coverage.jsonl')
    n = result['rounds']
    require([r['step'] for r in coverage] == list(range(1, n+1)), 'Coverage history')
    all_rows = np.asarray([r['slots'] for r in coverage])
    require(all_rows.shape == (n, len(meta), 3) and all_rows.dtype.kind == 'i' and
            (all_rows >= 0).all() and (all_rows.sum((1, 2)) == args.n*24).all(), 'Invalid sample counts')
    has_tail = np.array([m['tail_steps'] > 0 for m in meta.values()])
    require(not all_rows[:, ~has_tail, 1].any(), 'Appended steps on a reference without a tail')
    teachers = np.array([m['teacher'] for m in meta.values()])
    resume = resume_history is not None
    history = resume_history if resume else baseline
    timings, reset_stamps = [], {}
    lr, free = args.lr, float('inf')
    for i, (samples, event) in enumerate(zip(all_rows, training), start=1):
        if (not resume and i in (5, 13, 25)) or (i-1) % args.check == 0:
            path = folder/f'resets{i:04}.json'
            reset = read(path)
            expect = expected_resets(i, meta, history, baseline, resume)
            require(list(reset) == list(meta) and list(expect) == list(meta), f'Reset keys {i}')
            p = np.array(list(reset.values()))
            require(np.isclose(p.sum(), 1.) and np.allclose(p, list(expect.values()), rtol=1e-6, atol=1e-10),
                    f'Reset probabilities at step {i}')
            reset_stamps[str(i)] = digest(path)
        require(not samples[p == 0].any(), f'Sampled disabled motion at step {i}')
        require(event['samples'] == samples.sum(0).tolist() and event['teacher'] == samples[teachers].sum()
                and event['n'] == args.n and event['total'] == args.n*24*i, f'Event sample totals {i}')
        timings.append(event['sec'])
        gain = 1. if resume else min(1., max(0., (i-4)/20))
        noise = .062 if resume else .090-.028*min(1., i/96)
        require(event['sec'] > 0 and event['sps'] == round(event['total']/sum(timings))
                and event['gain'] == gain and event['kl'] >= 0 and event['sd'] == noise,
                f'Update schedule {i}')
        if event['kl'] > .025:
            lr = max(.000002, lr/1.45)
        elif event['kl'] < .010:
            lr = min(.00025, lr*1.25)
        require(event['lr'] == lr and 850 <= event['min_free_mib'] <= free, f'Learning rate or GPU event {i}')
        free = event['min_free_mib']
        if i in check_steps:
            history = read(folder/f'check{i:04}.json')
    require(result['timings'] == timings and result['seconds'] == sum(timings)
            and result['sps'] == training[-1]['sps'], 'Timing or throughput mismatch')
    require(list(result['samples']) == list(meta) and list(result['samples'].values()) ==
            all_rows.sum(0).tolist(), 'Result coverage')
    require(len(reset_stamps) == len(list(folder.glob('resets*.json'))), 'Unexpected extra reset files')
    return all_rows, reset_stamps


def rescore(items, baseline, meta, reps):
    """Check each training statistic and recompute group scores and forgetting."""
    require(list(items) == list(meta), 'Training check slots')
    stats = {}
    for key, m in meta.items():
        v = items[key]
        require(v['group'] == m['group'] and v['name'] == m['name'] and v['reps'] == reps and
                v['planned'] == m['native_steps'] + m['tail_steps'] + 60, f'Check metadata: {key}')
        require(0 <= v['pass_rate'] <= v['completed'] <= 1 and 1 <= v['steps'] <= v['planned']
                and all(abs(v[f]*reps-round(v[f]*reps)) < 1.e-6 for f in ('pass_rate', 'completed', 'steps'))
                and (v['pass_rate'] > 0 or not v['at_origin']) and (v['pass_rate'] < 1 or v['at_origin'])
                and np.isfinite([v['q'], v['xy']]).all() and min(v['q'], v['xy']) >= 0, f'Invalid score: {key}')
    for group in GROUPS:
        keys = [k for k, m in meta.items() if m['group'] == group]
        failed = [k for k in keys if items[k]['pass_rate'] < .5]
        stats[group] = len(keys)-len(failed)
        stats[group+'_fail'] = failed
        stats[group+'_rate'] = float(np.mean([items[k]['pass_rate'] for k in keys]))
    old = [k for k, m in meta.items() if m['group'] == 'old']
    stats['forgot'] = sum(max(0., baseline[k]['pass_rate']-items[k]['pass_rate']) for k in old)/len(old)
    stats['lost'] = [k for k in stats['old_fail'] if baseline[k]['pass_rate'] >= .5]
    stats['gate'] = (stats['old'] >= 86 and stats['forgot'] <= .01 and not stats['lost']
                     and stats['fix'] >= 80 and stats['new'] >= 16)
    return stats


def check_optimizer(state, net, lr, step, previous_updates=0):
    group, = state['param_groups']
    ids = group['params']
    require(group['lr'] == lr and set(ids) == set(state['state']) and
            len(ids) == len(list(net.parameters())), 'Optimizer configuration')
    for j, parameter in zip(ids, net.parameters()):
        data = state['state'][j]
        require(data['step'].item() == previous_updates+4*6*step and all(
            data[f].shape == parameter.shape and torch.isfinite(data[f]).all()
            for f in ('exp_avg', 'exp_avg_sq')), f'Optimizer update {step}/{j}')


def checkpoint(path, cfg, step, checks, seen, timings, actor, critic, event):
    cp = torch.load(path, weights_only=True, map_location='cpu')
    require(all(cp[k] == v for k, v in cfg.items()) and cp['step'] == step and cp['checks'] == checks
            and cp['timings'] == timings and cp['rng'].dtype == torch.uint8 and cp['rng'].numel() > 0
            and cp['seen'].dtype == torch.int64 and np.array_equal(cp['seen'].numpy(), seen.ravel()),
            f'Checkpoint training history {step}')
    for k in ('index', 'amp', 'lead', 'twist'):
        require(torch.equal(cp['model'][k], getattr(actor, k)), f'Changed actuator or channel map {k}')
    require(cp['model']['gain'].item() == np.float32(event['gain']), f'Adapter gain {step}')
    for model, tag, opt, lr in [(actor, 'model', 'pa', event['lr']), (critic, 'critic', 'pc', .00045)]:
        require(all(torch.isfinite(v).all() for v in cp[tag].values()), f'Nonfinite {tag}')
        require(not torch.equal(model.state_dict()['net.0.weight' if tag == 'model' else '0.weight'],
                                cp[tag]['net.0.weight' if tag == 'model' else '0.weight']),
                f'{tag} unchanged between checks')
        model.load_state_dict(cp[tag], strict=True)
        check_optimizer(cp[opt], model, lr, step, cfg.get('previous_updates', 0))


def describe(rows, meta):
    totals = rows.sum(0)

    def report(keys):
        indices = [i for i, key in enumerate(meta) if key in keys]
        matrix = totals[indices]
        counts = dict(zip(PHASES, matrix.sum(0).tolist()))
        length = np.array([meta[k]['native_steps'] for k in keys])
        equivalent = matrix[:, 0] / length
        shortest = int(equivalent.argmin())
        return dict(slots=len(keys), total=int(matrix.sum()), **counts,
                    min_native=int(matrix[:, 0].min()), min_native_key=keys[int(matrix[:, 0].argmin())],
                    min_native_per_step=float(equivalent[shortest]), min_per_step_key=keys[shortest],
                    missing_native=[k for k, n in zip(keys, matrix[:, 0]) if not n],
                    missing_tail=[k for k, n in zip(keys, matrix[:, 1]) if meta[k]['tail_steps'] and not n],
                    missing_hold=[k for k, n in zip(keys, matrix[:, 2]) if not n])
    return report(list(meta)), {g: report([k for k, v in meta.items() if v['group'] == g]) for g in GROUPS}


def gpu_check(folder, result, training):
    ticks = np.array(read(folder/'gpu.json'), float)
    require(ticks.ndim == 2 and ticks.shape[1] == 3 and len(ticks) > len(training)
            and np.isfinite(ticks).all() and (ticks[:, 1] >= 0).all()
            and (ticks[:, 2] >= 0).all() and (ticks[:, 2] <= 100).all(), 'GPU samples')
    # A final NVML read may happen after result.json but before the monitor joins.
    free = np.minimum.accumulate(ticks[:, 1])
    util = ticks[:, 2].cumsum()/np.arange(1, len(ticks)+1)
    total = result['total_mib']
    start = 0
    for r in [*training, result]:
        matches = np.flatnonzero((np.rint(free[start:]) == r['min_free_mib']) &
                                 (np.abs(100*free[start:]/total-r['free_pct']) <= .01) &
                                 (np.abs(util[start:]-r['gpu_pct']) <= .051))
        require(r['total_mib'] == total and matches.size, 'GPU meter report disagrees with NVML')
        start += int(matches[0])+1
    return dict(samples=len(ticks), total_mib=total, min_free_mib=round(float(free[-1])),
                free_pct=round(100*float(free[-1])/total, 2), mean_gpu_pct=round(float(util[-1]), 1))


def initialize_checks(folder, args, cfg):
    bank, meta = load('cpu')
    audit = read(OUT/'audit.json')
    require(audit['verified'] and audit['data'] == digest(OUT/'packed.npy')
            and audit['script'] == digest(HERE/'bank444.py') and audit['training'] == digest(OUT/'training.json')
            and audit['all_rows'] == list(bank.data.shape), 'Training bank audit')
    baseline = read(ROOT/'U443/eval/summary.json')['items']
    teachers = [k for k in meta if meta[k]['teacher']]
    require(teachers == [k for k in meta if k.startswith('old_') and baseline[k]['pass_rate'] >= .5]
            and len(teachers) == 86 and len(meta) == 270 and len({m['source'] for m in meta.values()}) == 111
            and Counter(m['group'] for m in meta.values()) == dict(zip(GROUPS, [87, 87, 24, 24, 24, 24])),
            'Teacher or cohort membership')
    actor, critic, teacher = initialize('cpu')
    parent = torch.load(CHECKPOINT, weights_only=True, map_location='cpu')
    require(digest(CHECKPOINT) == MODEL and not any(p.requires_grad for p in teacher.parameters())
            and all(torch.equal(v, parent['model'][k]) for k, v in teacher.state_dict().items()),
            'Frozen teacher identity')
    r = bank.data[::9]
    y = obs(r[:, 80:155], r[:, :348], r.new_zeros(len(r), 15))
    masked = y[:, :283].clone()
    masked[:, TWIST] = 0
    diff = (teacher(masked)-actor(y)).abs().max().item()
    require(diff < .00002 and y[:, 283:287].abs().max() < .00001 and 0 <= cfg['init_diff'] < .00002,
            'Initial masked teacher equivalence')
    expected = dict(schema='u444.1', nobs=NOBS, parent=MODEL, run=args.job, init_diff=cfg['init_diff'],
                    actor_params=sum(p.numel() for p in actor.parameters()), n=args.n, step_size=args.n*24,
                    seed=args.seed, protocol=digest(folder/'protocol.json'))
    if hasattr(args, 'resume'):
        expected.update(init_diff=0., resume_sha256=cfg['resume_sha256'], previous_updates=cfg['previous_updates'])
    require(cfg == expected, 'Training configuration')
    return meta, baseline, actor, critic, teachers, diff


def resume_checks(args, cfg, actor, critic, ancestry):
    """Check the previous job in memory. Never replace a prior report or set a CUDA RNG."""
    previous = audit(args.resume, ancestry)
    folder = U/args.resume
    prior_cfg = read(folder/'config.json')
    prior_step = previous['step']
    path = folder/f'policy{prior_step:04}.pt'
    check = folder/f'check{prior_step:04}.json'
    updates = prior_cfg.get('previous_updates', 0) + 24*prior_step
    require(cfg['resume_sha256'] == previous['sha256'] == digest(path) and
            cfg['previous_updates'] == updates and previous['parent'] == cfg['parent'] == MODEL
            and previous['stamps'][str(prior_step)]['check'] == digest(check), 'Resume checkpoint lineage')
    source = torch.load(path, weights_only=True, map_location='cpu')
    actor.load_state_dict(source['model'], strict=True)
    critic.load_state_dict(source['critic'], strict=True)
    check_optimizer(source['pa'], actor, args.lr, 0, updates)
    check_optimizer(source['pc'], critic, .00045, 0, updates)
    require(source['rng'].dtype == torch.uint8 and source['rng'].numel() > 0, 'Missing resume RNG')
    lineage = dict(job=args.resume, step=prior_step, previous_updates=updates,
                   sha256=previous['sha256'], check=digest(check), result=previous['result'],
                   protocol=previous['protocol'], initial_lr=args.lr,
                   rng_sha256=hashlib.sha256(source['rng'].numpy().tobytes()).hexdigest())
    if (folder/'audit.json').exists():
        prior = read(folder/'audit.json')
        require(all(prior[k] == previous[k] for k in
                    ('verified', 'gate', 'step', 'sha256', 'result', 'protocol', 'bank', 'checks', 'stamps')),
                'Previous audit disagrees with reconstructed history')
        lineage['audit'] = digest(folder/'audit.json')
    return read(check), lineage


@torch.no_grad()
def audit(job, ancestry=()):
    require(job.isidentifier() and job not in ancestry, 'Invalid or cyclic training history')
    folder = U/job
    result = read(folder/'result.json')
    cfg = read(folder/'config.json')
    settings = read(folder/'protocol.json')
    args = Namespace(**settings['config'])
    verify_protocol = protocol
    if hasattr(args, 'resume'):
        require(isinstance(args.resume, str) and args.resume.isidentifier()
                and args.resume not in (*ancestry, job), 'Invalid preceding job')
        from focus444 import protocol as focus_protocol
        verify_protocol = focus_protocol
    require(args.job == job and settings == verify_protocol(args) and all(result[k] == v for k, v in cfg.items())
            and args.distill > 0 and args.check >= 1 and args.n >= 270, 'Training lineage')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    meta, baseline, actor, critic, teachers, diff = initialize_checks(folder, args, cfg)
    resume_history, extra = None, {}
    if hasattr(args, 'resume'):
        resume_history, extra['resume'] = resume_checks(args, cfg, actor, critic, (*ancestry, job))
    count = result['rounds']
    require(0 < count <= args.rounds, 'Round count')
    indices = [i for i in range(1, count+1) if i % args.check == 0 or i == args.rounds]
    require(indices and indices[-1] == count, 'Missing terminal check')
    for tag, suffix in [('policy', '.pt'), ('check', '.json'), ('stamp', '.json')]:
        require({p.name for p in folder.glob(tag+'*'+suffix)} ==
                {f'{tag}{i:04}{suffix}' for i in indices}, f'Checkpoint file set: {tag}')
    training, events, event_hash = dashboard(job, indices, count)
    rows, resets = validate_samples(folder, args, meta, result, training, indices, baseline, resume_history)
    coverage, groups = describe(rows, meta)
    checks, stamps, streak = {}, {}, 0
    reps = args.n//len(meta)
    for i in indices:
        label = str(i)
        stamp = read(folder/f'stamp{i:04}.json')
        check = folder/f'check{i:04}.json'
        path = folder/f'policy{i:04}.pt'
        stats = rescore(read(check), baseline, meta, reps)
        streak = streak+1 if i >= 24 and stats['gate'] else 0
        checks[label] = stats
        require(stamp == dict(file=str(path), sha256=digest(path), check=digest(check),
                              stats=stats, streak=streak) and all(events[i][k] == v for k, v in stats.items())
                and (i == count or streak < 2), f'Stamp, dashboard or stopping rule at {i}')
        checkpoint(path, cfg, i, checks, rows[:i].sum(0), result['timings'][:i], actor, critic, training[i-1])
        stamps[label] = dict(stamp=digest(folder/f'stamp{i:04}.json'), sha256=stamp['sha256'],
                             check=stamp['check'], streak=streak)
    gate = streak >= 2
    require(result['gate'] == gate and (gate or count == args.rounds) and result['checks'] == checks,
            'Gate or stop decision')
    gpu = gpu_check(folder, result, training)
    require(settings == verify_protocol(args) and read(folder/'result.json') == result, 'Run changed during audit')
    return dict(**extra, verified=True, gate=gate, step=count, sha256=stamp['sha256'], file=str(path),
                job=job, script=digest(Path(__file__)), parent=MODEL, bank=settings['bank'],
                protocol=cfg['protocol'], result=digest(folder/'result.json'), config=digest(folder/'config.json'),
                coverage_sha256=digest(folder/'coverage.jsonl'), dashboard_events=event_hash,
                checks=checks, last_two=indices[-2:], streak=streak, stamps=stamps, resets=resets,
                teacher=dict(slots=len(teachers), keys=teachers, samples=sum(r['teacher'] for r in training),
                             distill=args.distill, cpu_init_diff=diff, training_init_diff=cfg['init_diff']),
                coverage=coverage, groups=groups, gpu=gpu, gpu_sha256=digest(folder/'gpu.json'),
                n=args.n, repetitions=reps, excluded_per_check=args.n-reps*len(meta),
                samples_per_iteration=args.n*24, seconds=result['seconds'], sps=result['sps'],
                limits=['Coverage counts are phase totals. Dividing by reference length gives equivalent '
                        'passes, not a minimum per individual frame.',
                        'Training checks store aggregate motion scores, not full trajectories. The independent '
                        '16-origin physics acceptance is a separate step.',
                        'This verifies lineage and consistency, not a replay of gradients or physics.'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job')
    name = parser.parse_args().job
    report = audit(name)
    output = U/name/'audit.json'
    save(output, report)
    print('VERIFIED', output, 'step', report['step'], 'gate', report['gate'], report['last_two'],
          report['coverage'], report['sha256'], flush=True)
