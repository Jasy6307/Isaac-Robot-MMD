"""Frozen U4.3 inference variants on the sealed U43danceFix references."""
import argparse
import json
import os
from pathlib import Path
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'output/mimicnow_h1'
FIX = ROOT / 'U43danceFix'
RUN = ROOT / 'U432dance'
TAGS = ('U431', 'U432')
BASELINE_SHA = '6b2a2db63fd67a034c99659e5b97924c4601b9bb3cfed20e442e9519307c6eb1'
FREEZE_SHA = '5e448eadefade2bd6aa94fd819ecfbd8d51a7c2a68b080a5e612a21a058a55dd'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')


def prepare(version):
    from dancefix_results import prepare_plan, read, require
    from src.motion_library import digest

    require(version in TAGS, version)
    require(digest(ROOT / 'U43/freeze.json') == FREEZE_SHA, 'Changed U43 freeze record')
    require(digest(FIX / 'audit.json') == BASELINE_SHA, 'Changed U43danceFix audit')
    original, refs = prepare_plan('U43', FIX)
    require(read(FIX / 'U43/plan.json') == original, 'Original test plan changed')
    baseline = read(FIX / 'audit.json')
    require(original['manifest'] == baseline['manifest'], 'Different dance manifest')
    for mode in original['modes']:
        d = FIX / 'U43' / mode
        old = baseline['runs'][mode]['U43']
        require(old['checkpoint'] == original['sha256'] and old['result'] == digest(d/'result.json')
                and old['actual'] == digest(d/'actual.npz'), d)
        for k in refs:
            require(digest(d/(k+'.pt')) == old['items'][k]['sha256'], f'U43 {mode} {k}')
    dependencies = ('src/u432.py', 'configs/anon_v4.json', 'configs/anon_h1_symmetric.usda',
                    'dancefix_results.py', 'dance43_audit.py')
    if version == 'U432':
        dependencies += ('src/balance432.py',)
    plan = dict(original, version=version, original_script=original['script'],
                script=digest(Path(__file__)), baseline_audit=BASELINE_SHA, freeze=FREEZE_SHA,
                inference_files={k: digest(HERE / k) for k in dependencies},
                feedback='four previous measured foot force samples, reset at each clip')
    return plan, refs


def network(tag, plan, device):
    from src.u432 import U431, U432
    return {'U431': U431, 'U432': U432}[tag](Path(plan['checkpoint']), device)


def run(version, out):
    import numpy as np
    from scipy.spatial.transform import Rotation
    import torch
    from dance43_audit import require, score
    from src.lower_validation import evaluate
    from src.motion_library import digest
    from src.physx_env import H1PhysX

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan, refs = prepare(version)
    save(out / 'plan.json', plan)
    net = network(version, plan, 'cuda:0')
    frames = []

    class Recorded(H1PhysX):
        actor = None

        def step(self, *args, **kwargs):
            require(kwargs['min_height'] == .70, 'Unexpected termination height')
            t = super().step(*args, **kwargs)
            if self.actor is None:
                # The lifted clearing step never enters the measured trajectory or controller.
                require('end_frame' not in kwargs, 'Unbound controller on a measured step')
                return t
            dbg = self.actor.debug
            self.diagnostics.append(None if dbg is None else dbg.detach().clone())
            self.actor.observe(t['contact'].clone())
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:, :3] -= self.origins[0]
            frames.append(pose)
            return t

    e = Recorded(1)
    for mode, order in plan['modes'].items():
        dest = out / mode
        dest.mkdir()
        frames.clear()
        metrics = {}
        for k in order:
            m, x, _ = refs[k]
            require(digest(FIX / 'inputs' / (k+'.npz')) == m['hash'], k)
            r = torch.tensor(x, device=e.device)
            quat = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
            e.initial[0] = torch.tensor(np.r_[x[0, :3], quat, x[0, 12:]], device=e.device)
            start = len(frames)
            if mode == 'clear':
                tmp = e.initial.clone()
                tmp[:, 2] += 1.
                e.reset(states=tmp)
                t = e.step(r[0:1, 18:49] / e.scale, min_height=.70)
                require(float(t['contact'].abs().max()) < 1.e-6, 'Clearing step had contact')
            e.diagnostics = []

            def act(s, r1):
                # Bind only after the shared evaluator has reset the episode clock.
                if e.actor is None:
                    e.actor = net.bind(r, e.frame)
                    require(bool(e.actor.active), f'{version} inactive for {k}')
                return e.actor(s, r1)

            path = dest / (k + '.pt')
            evaluate(e, act, r, 3, path)
            e.actor = None
            tr = torch.load(path, weights_only=True, map_location='cpu')
            n = len(tr['s1'])
            require(n == len(frames) - start == len(e.diagnostics) and
                    all(torch.isfinite(v).all() for v in tr.values()), f'{k} invalid trace')
            width = 0
            if any(y is not None for y in e.diagnostics):
                require(all(y is not None and y.ndim == 2 and y.shape[0] == 1
                            for y in e.diagnostics), 'Inconsistent controller diagnostics')
                tr['debug'] = torch.stack(e.diagnostics).cpu()
                require(torch.isfinite(tr['debug']).all(), 'Non-finite controller diagnostics')
                width = tr['debug'].shape[-1]
                torch.save(tr, path)
            s0 = tr['s'][0].clone()
            if (s0[0, 3:7] * e.initial[0, 3:7].cpu()).sum() < 0:
                s0[:, 3:7] *= -1
            require(torch.allclose(s0, e.initial.cpu(), atol=1.e-5, rtol=0), 'Initial state changed')
            measured = score(x, tr)
            require(measured['terminated'] or n == 180, 'Truncated trace')
            metrics[k] = dict(**measured, name=m['name'], label=k, start=start,
                              ref_hash=m['hash'], original_hash=m['original_hash'],
                              mobile=True, active=True, observed_steps=n, debug_width=width,
                              trace=digest(path))
            print('TEST', version, mode, k, n, 'q_deg', round(measured['q_deg'], 2),
                  'xy_cm', round(100 * measured['xy_m'], 2), measured['fail'], flush=True)
            save(dest / 'progress.json', metrics)
        require(prepare(version)[0] == plan, 'Frozen inputs changed during evaluation')
        poses = torch.stack(frames).cpu().numpy()
        require(np.isfinite(poses).all(), 'Invalid link poses')
        np.savez(dest / 'actual.npz', poses=poses, names=e.links)
        save(dest / 'result.json', dict(**plan, mode=mode, metrics=metrics,
                                        poses=digest(dest / 'actual.npz')))
        print('DONE', version, mode, sum(m['passed'] for m in metrics.values()), 'dance',
              sum(min(m['steps'], 120) for m in metrics.values()), 'total', len(frames), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=TAGS)
    parser.add_argument('--check-only', action='store_true', help='CPU-only check without writes')
    args = parser.parse_args()
    if args.check_only:
        import torch
        torch.set_num_threads(1)
        plan, refs = prepare(args.version)
        net = network(args.version, plan, 'cpu')
        from dance43_audit import require
        with torch.no_grad():
            for key, (_, x, _) in refs.items():
                tr = torch.load(FIX / 'U43/main' / (key+'.pt'), map_location='cpu', weights_only=True)
                ref = torch.from_numpy(x)
                clock = torch.zeros(1, dtype=torch.long)
                actor = net.bind(ref, clock)
                require(bool(actor.active), key)
                for i in range(2):
                    command = actor(tr['s'][i], ref[i+1:i+2])
                    require(command.shape == (1, 31) and torch.isfinite(command).all(), key)
                    clock.add_(1)
                    actor.observe(tr['contact'][i])
                print('CHECK', key, None if actor.debug is None else tuple(actor.debug.shape))
        print('PASS', args.version, plan['manifest'], plan['sha256'])
        return
    out = RUN / args.version
    out.mkdir(parents=True, exist_ok=False)
    (out / 'pid.txt').write_text(str(os.getpid()), encoding='ascii')
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0',
                           disable_viewport_updates=True, limit_cpu_threads=2)).app
    code = 1
    try:
        run(args.version, out)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == '__main__':
    main()
