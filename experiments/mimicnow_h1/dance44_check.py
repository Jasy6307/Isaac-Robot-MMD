"""A single forward-order dance regression check after U4.4 size selection.

The frozen U4.3.2 baseline is independently replayed on CPU. Only the U4.4
candidate gets a new PhysX rollout. No result enters model selection.
"""
import argparse
import json
import os
from pathlib import Path
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/'output/mimicnow_h1'
OLD = ROOT/'U432dance'
OUT = ROOT/'U44/dance'
CHOICE = ROOT/'U44/size_choice.json'
HISTORICAL = 'e04b451673f1aabe352be81b54075ff28481ccbeaa5b2a29cd22b56c9efd1252'
ORDER = ['D01', 'D02', 'D03', 'D04']


def selection():
    from dance432_audit import digest, require, read
    h = digest(CHOICE)
    best = read(CHOICE)['best']
    path = Path(best['file'])
    require(path.is_absolute() and path.name == 'policy0036.pt' and best['arm'], 'Invalid size choice')
    require(digest(path) == best['weights'] and digest(CHOICE) == h, 'Chosen weights or selection changed')
    return best, h


def policy(best, device):
    import torch
    from bank44 import CP, HASH
    from dance432_audit import digest, require
    from src.u432 import U432
    from src.u44 import U44
    file = Path(best['file'])
    require(digest(CP) == HASH and digest(file) == best['weights'], 'Checkpoint digest')
    model = U432(CP, device)
    candidate = U44(file, device)
    for key in ('lead', 'amp', 'index'):
        require(torch.equal(getattr(model.actor, key), getattr(candidate.actor, key)), key+' changed')
    # Preserve U432.bind, including its observation guard and causal contact compensation.
    model.actor = candidate.actor
    return model


def history():
    from dance432_audit import audit_variant, check_config, digest, load, prepare, read, require
    audit = OLD/'audit.json'
    require(digest(audit) == HISTORICAL, 'Historical U432dance audit changed')
    archive = read(audit)
    robot = load()
    plan, refs = prepare('U432')
    require(plan['modes']['main'] == list(refs) == ORDER, 'Unexpected dance order')
    require(archive['script'] == digest(HERE/'dance432_audit.py') and
            archive['inference_files']['U432'] == plan['inference_files'] and
            archive['config'] == check_config(robot) and archive['manifest'] == plan['manifest'] and
            archive['motion_hashes'] == plan['motion_hashes'], 'U432 protocol changed')
    baseline, traces = audit_variant(OLD/'U432/main', 'main', plan, refs, robot)
    require(baseline == archive['runs']['main']['U432'], 'Baseline CPU replay differs from audited data')
    return plan, refs, baseline, traces


def inputs(best, choice_sha):
    import torch
    from dance432_audit import digest, require
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    plan, refs, old, traces = history()
    file = Path(best['file'])
    require(digest(file) == best['weights'], 'U44 checkpoint changed')
    state = torch.load(file, map_location='cpu', weights_only=True)
    require(state['schema'] == 'u44.1' and state['parent'] == plan['sha256'] and state['nobs'] == 283
            and state['step'] == 36, 'Unexpected U44 checkpoint')
    info = dict(best=best, size_choice_sha256=choice_sha, baseline_audit_sha256=HISTORICAL,
                checkpoint=best['file'], sha256=best['weights'], parent=plan['sha256'],
                checkpoint_metadata={k: state[k] for k in ('run', 'size', 'method', 'step', 'stage', 'pilot')},
                inference='U432.bind with U44.actor', mode='main', order=ORDER,
                environments=1, physics_hz=120, control_hz=30, active_steps=120, hold_steps=60,
                min_height=.70, manifest=plan['manifest'], motion_hashes=plan['motion_hashes'],
                files={name: digest(HERE/name) for name in ('dance44_check.py', 'src/u44.py', 'bank44.py',
                       'dance432_audit.py', 'dance432_eval.py', 'configs/h1.yaml', *plan['inference_files'])})
    return info, refs, old, traces


def probe(info, refs, old_traces):
    """Exercise the candidate with archived states only, without grading those actions."""
    import torch
    from dance432_audit import require
    from src.balance432 import DEBUG
    net = policy(info['best'], 'cpu')
    with torch.no_grad():
        for k, (_, x, _) in refs.items():
            tr = old_traces[k]
            ref, frame = torch.from_numpy(x), torch.zeros(1, dtype=torch.long)
            actor = net.bind(ref, frame)
            require(actor.active, 'Inactive dance protection '+k)
            for i in range(3):
                cmd = actor(tr['s'][i], ref[i+1:i+2])
                require(cmd.shape == (1, 31) and torch.isfinite(cmd).all(), 'Invalid command '+k)
                require(actor.debug.shape == (1, len(DEBUG)) and torch.isfinite(actor.debug).all(), 'Feedback '+k)
                frame.add_(1)
                actor.observe(tr['contact'][i].clone())
    print('CPU PREFLIGHT ONLY', info['best']['arm'], info['sha256'], ORDER, flush=True)


def collect(info, refs):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import torch
    from dance432_audit import digest, require, score
    from src.lower_validation import evaluate
    from src.physx_env import H1PhysX
    torch.set_num_threads(2)
    net = policy(info['best'], 'cuda:0')
    frames = []

    class Recorded(H1PhysX):
        actor = None

        def step(self, *args, **kw):
            require(kw['min_height'] == .70 and self.actor is not None, 'Unscored control step')
            tr = super().step(*args, **kw)
            self.diagnostics.append(self.actor.debug.detach().clone())
            self.actor.observe(tr['contact'].clone())
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:, :3] -= self.origins[0]
            frames.append(pose)
            return tr

    e = Recorded(1)
    require(e.substeps == 4 and abs(e.dt*120-1) < 1.e-8, 'Physics clock')
    hashes = {}
    for k in ORDER:
        m, x, _ = refs[k]
        require(digest(ROOT/'U43danceFix/inputs'/(k+'.npz')) == m['hash'], k+' reference changed')
        ref = torch.tensor(x, device=e.device)
        quat = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
        e.initial[0] = torch.tensor(np.r_[x[0, :3], quat, x[0, 12:]], device=e.device)
        e.diagnostics = []
        start = len(frames)

        def act(state, row):
            if e.actor is None:
                require(int(e.frame[0]) == 0, 'Bind after reset')
                e.actor = net.bind(ref, e.frame)
                require(bool(e.actor.active), 'U432 guard must be active on '+k)
            return e.actor(state, row)

        path = OUT/(k+'.pt')
        evaluate(e, act, ref, 3, path)
        e.actor = None
        tr = torch.load(path, weights_only=True, map_location='cpu')
        tr['debug'] = torch.stack(e.diagnostics).cpu()
        require(len(tr['s']) == len(e.diagnostics) == len(frames)-start and
                all(torch.isfinite(v).all() for v in tr.values()), 'Invalid rollout '+k)
        torch.save(tr, path)
        hashes[k] = digest(path)
        row = score(x, tr)
        print('MEASURED', k, row['steps'], row['fail'], flush=True)
    np.savez(OUT/'actual.npz', names=e.links, poses=torch.stack(frames).cpu().numpy())
    return hashes


def compare(info, refs, baseline, old_traces, hashes):
    import numpy as np
    import torch
    from dance432_audit import (actuator_check, check_feedback, controls, digest, Kinematics, load,
                               paired, replay, require, score, series, summarize, validate_trace)
    torch.set_num_threads(1)
    robot = load()
    ctrl, fk = controls(robot), Kinematics(robot)
    net = policy(info['best'], 'cpu')
    with np.load(OUT/'actual.npz') as f:
        names = f['names'].tolist()
        require(len(names) == 35 and set(names) == set(fk.names), 'Link names changed')
        poses = f['poses'][:, [names.index(n) for n in fk.names]]
    require(np.isfinite(poses).all() and poses.shape[1:] == (35, 7), 'Invalid pose trace')
    start, items, traces = 0, {}, {}
    for k in ORDER:
        meta, x, sole = refs[k]
        file = OUT/(k+'.pt')
        require(digest(file) == hashes[k], 'Changed trace '+k)
        tr = torch.load(file, map_location='cpu', weights_only=True)
        require(torch.equal(old_traces[k]['s'][0], tr['s'][0]), k+' reset differs from U432')
        n = len(tr['s'])
        fk_error = validate_trace(file, x, tr, poses[start:start+n], fk)
        pd = actuator_check(tr, ctrl)
        err, dbg = replay(net, x, tr, ctrl)
        check_feedback('U432', tr, dbg)
        items[k] = dict(**score(x, tr), label=k, name=meta['name'], start=start,
                        ref_hash=meta['hash'], guard_active=True, observed_steps=n,
                        geometry_error=fk_error, replay_rad=err, first_pd_error=pd, debug=dbg,
                        sha256=hashes[k], measured=summarize([series(x, sole, tr, n)]),
                        active=summarize([series(x, sole, tr, min(n, 120))]))
        traces[k] = tr
        start += n
    require(len(poses) == start, 'Surplus frames')
    candidate = dict(checkpoint=info['sha256'], actual=digest(OUT/'actual.npz'), items=items, steps=start,
                     active_steps=sum(min(120, m['steps']) for m in items.values()),
                     passed=[k for k in ORDER if items[k]['passed']],
                     active_done=[k for k in ORDER if items[k]['active_done']])
    common = paired(refs, dict(U432=old_traces, U44=traces))
    delta = {k: items[k]['steps']-baseline['items'][k]['steps'] for k in ORDER}
    changes = dict(steps=candidate['steps']-baseline['steps'], per_clip_steps=delta,
                   active_steps=candidate['active_steps']-baseline['active_steps'],
                   lost_passes=[k for k in baseline['passed'] if k not in candidate['passed']],
                   gained_passes=[k for k in candidate['passed'] if k not in baseline['passed']],
                   lost_active=[k for k in baseline['active_done'] if k not in candidate['active_done']],
                   gained_active=[k for k in candidate['active_done'] if k not in baseline['active_done']],
                   shorter=[k for k, d in delta.items() if d < 0], longer=[k for k, d in delta.items() if d > 0])
    return dict(**info, baseline=baseline, candidate=candidate, metrics=items, paired=common, delta=changes)


def run():
    from dance432_audit import require, save
    info, refs, baseline, old = inputs(*selection())
    save(OUT/'plan.json', info)
    hashes = collect(info, refs)
    report = compare(info, refs, baseline, old, hashes)
    require(inputs(*selection())[0] == info, 'Inputs changed during the trial')
    save(OUT/'results.json', report)
    print('VERIFIED', info['best']['arm'], report['delta'], OUT/'results.json', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check-only', action='store_true', help='Read-only CPU preflight of the selected candidate')
    args = cli.parse_args()
    if args.check_only:
        info, refs, _, old = inputs(*selection())
        probe(info, refs, old)
        return
    if not CHOICE.is_file():
        raise FileNotFoundError(CHOICE)
    OUT.mkdir(exist_ok=False)
    (OUT/'pid.txt').write_text(str(os.getpid()), encoding='ascii')
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0', disable_viewport_updates=True, limit_cpu_threads=2)).app
    code = 1
    try:
        run()
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
