"""Paired CL dance regression against the archived U4.3.2 main trials.

One Kit session, one PhysX environment. Run the locked pilot, then the locked
full-sized batch checkpoint, with a fresh controller on each 4+2 second clip.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import dance44_check as prior

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/'output/mimicnow_h1'
LOCK = ROOT/'U442b/locked.json'
OUT = LOCK.parent/'dance'
VERSIONS = ('pilot', 'full')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def locked(path=LOCK):
    """Check identity before opening an output directory or starting Kit."""
    payload = path.read_bytes()
    entries = json.loads(payload.decode('utf-8-sig'))
    for name in VERSIONS:
        file = Path(entries[name]['file'])
        require(file.is_absolute() and digest(file) == entries[name]['sha256'], name+' checkpoint digest')
    require(entries['pilot']['sha256'] != entries['full']['sha256'], 'Identical checkpoints in locked.json')
    return entries, hashlib.sha256(payload).hexdigest()


def metadata(path, name, parent):
    import torch
    cp = torch.load(path, map_location='cpu', weights_only=True)
    require(cp['schema'] == 'u44.1' and cp['parent'] == parent and cp['nobs'] == 283 and
            cp['method'] == 'C' and cp['size'] == 'L' and cp['step'] == 36, 'Expected CL step 36 from U43')
    n = cp['n']
    require(n == 8192 if name == 'pilot' else n > 8192, name+' unexpected batch size')
    result = {k: cp[k] for k in ('run', 'size', 'method', 'step', 'stage', 'pilot', 'n', 'step_size', 'rounds')}
    result['initial_lr'] = cp['recipe']['config']['lr']
    return result


def prepare(entries, lock_sha):
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    plan, refs, baseline, traces = prior.history()
    code = ('dance442b.py', 'dance44_check.py', 'dance432_audit.py', 'dance432_eval.py', 'bank44.py',
            'src/u44.py', 'configs/h1.yaml', *plan['inference_files'])
    common = dict(lock_sha256=lock_sha, baseline_audit_sha256=prior.HISTORICAL, parent=plan['sha256'],
                  inference='U432.bind with U44.actor', mode='main', order=prior.ORDER,
                  session_order=list(VERSIONS), environments=1, physics_hz=120, control_hz=30,
                  active_steps=120, hold_steps=60, min_height=.70, manifest=plan['manifest'],
                  motion_hashes=plan['motion_hashes'], files={name: digest(HERE/name) for name in code})
    plans = {}
    for name in VERSIONS:
        entry = entries[name]
        path = Path(entry['file'])
        checkpoint = metadata(path, name, plan['sha256'])
        require(digest(path) == entry['sha256'], name+' changed during load')
        plans[name] = dict(**common, version=name, checkpoint=str(path), sha256=entry['sha256'],
                           checkpoint_metadata=checkpoint,
                           best=dict(arm='CL', file=str(path), weights=entry['sha256']))
    return plans, refs, baseline, traces


def environment():
    from src.physx_env import H1PhysX

    class Recorded(H1PhysX):
        actor = None

        def step(self, *args, **kw):
            require(kw['min_height'] == .70 and self.actor is not None, 'Unscored physics step')
            row = super().step(*args, **kw)
            self.debug_rows.append(self.actor.debug.detach().clone())
            self.actor.observe(row['contact'].clone())
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:, :3] -= self.origins[0]
            self.frames.append(pose)
            return row

    e = Recorded(1)
    require(e.substeps == 4 and abs(e.dt*120-1) < 1.e-8, 'Unexpected PhysX clock')
    return e


def trial(e, plan, refs, dest):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import torch
    from dance432_audit import score
    from src.lower_validation import evaluate

    torch.set_num_threads(2)
    model = prior.policy(plan['best'], e.device)
    e.frames = []
    hashes = {}
    for key in prior.ORDER:
        m, x, _ = refs[key]
        require(digest(ROOT/'U43danceFix/inputs'/(key+'.npz')) == m['hash'], key+' reference changed')
        ref = torch.tensor(x, device=e.device)
        q = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
        e.initial[0] = torch.tensor(np.r_[x[0, :3], q, x[0, 12:]], device=e.device)
        offset = len(e.frames)
        e.actor, e.debug_rows = None, []

        def command(state, row):
            if e.actor is None:
                require(int(e.frame[0]) == 0, key+' controller bound before reset')
                e.actor = model.bind(ref, e.frame)
                require(bool(e.actor.active), key+' protection must be active')
            return e.actor(state, row)

        path = dest/(key+'.pt')
        evaluate(e, command, ref, 3, path)
        e.actor = None
        tr = torch.load(path, weights_only=True, map_location='cpu')
        tr['debug'] = torch.stack(e.debug_rows).cpu()
        require(len(tr['s']) == len(e.debug_rows) == len(e.frames)-offset and
                all(torch.isfinite(t).all() for t in tr.values()), key+' invalid trajectory')
        torch.save(tr, path)
        hashes[key] = digest(path)
        r = score(x, tr)
        print('MEASURED', plan['version'], key, r['steps'], r['fail'], flush=True)
    np.savez(dest/'actual.npz', names=e.links, poses=torch.stack(e.frames).cpu().numpy())
    return hashes


def audit(dest, plan, refs, baseline, history, hashes):
    """Reuse the original read-only FK, feedback and actor replay audit in this output folder."""
    previous = prior.OUT
    try:
        prior.OUT = dest
        return prior.compare(plan, refs, baseline, history, hashes)
    finally:
        prior.OUT = previous


def paired_results(refs, baseline_traces, reports):
    import torch
    from dance432_audit import paired
    traces = {}
    for name in VERSIONS:
        traces[name] = {}
        for key in prior.ORDER:
            path = OUT/name/(key+'.pt')
            require(digest(path) == reports[name]['metrics'][key]['sha256'], str(path))
            traces[name][key] = torch.load(path, weights_only=True, map_location='cpu')
    return dict(pilot_full=paired(refs, traces), all_three=paired(refs, dict(U432=baseline_traces, **traces)))


def run(lock):
    from dance432_audit import save
    plans, refs, baseline, traces = prepare(*lock)
    env = environment()
    reports = {}
    for name in VERSIONS:
        plan, dest = plans[name], OUT/name
        dest.mkdir()
        save(dest/'plan.json', plan)
        hashes = trial(env, plan, refs, dest)
        report = audit(dest, plan, refs, baseline, traces, hashes)
        require(locked() == lock, 'Selection changed during evaluation')
        save(dest/'results.json', report)
        reports[name] = report
        print('VERIFIED', name, report['candidate']['active_steps'], report['candidate']['passed'],
              report['delta'], flush=True)
    require(prepare(*locked())[0] == plans, 'Input or protocol changed')
    comparison = paired_results(refs, traces, reports)
    save(OUT/'comparison.json', dict(lock_sha256=lock[1], order=prior.ORDER,
         results_sha256={name: digest(OUT/name/'results.json') for name in VERSIONS}, **comparison))
    print('DONE', OUT, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check-only', action='store_true', help='Read-only CPU checks without starting Kit')
    args = cli.parse_args()
    lock = locked()
    if args.check_only:
        plans, refs, _, old = prepare(*lock)
        for name, info in plans.items():
            print(name, info['checkpoint_metadata'], flush=True)
            prior.probe(info, refs, old)
        require(locked() == lock, 'Changed inputs')
        return
    OUT.mkdir(exist_ok=False)
    (OUT/'pid.txt').write_text(str(os.getpid()), encoding='ascii')
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0', disable_viewport_updates=True, limit_cpu_threads=2)).app
    code = 1
    try:
        run(lock)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
