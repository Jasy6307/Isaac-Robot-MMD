"""One frozen-policy Isaac Sim session using only the sealed repaired dance references.

Use --check-only for CPU-only input validation. No training, no retiming, and
no changes to the pre-repair evaluation or the project's normal reset path.
"""
import argparse
import json
import os
from pathlib import Path
import traceback

ROOT = Path(__file__).resolve().parents[2] / 'output/mimicnow_h1'
RUN = ROOT / 'U43danceFix'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')


def run(version, out):
    # Import torch and the Isaac modules after AppLauncher starts Kit.
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    from src.motion_library import digest
    from dancefix_results import FROZEN, prepare_plan

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan, refs = prepare_plan(version, RUN)
    save(out / 'plan.json', plan)
    cp = Path(plan['checkpoint'])
    net = FROZEN[version][0](cp, 'cuda:0')
    frames = []

    class Recorded(H1PhysX):
        def step(self, *args, **kwargs):
            if kwargs['min_height'] != .70:
                raise ValueError('Dance termination threshold must remain 0.70 m')
            t = super().step(*args, **kwargs)
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:, :3] -= self.origins[0]
            frames.append(pose)
            return t

    e = Recorded(1)
    for mode, order in plan['modes'].items():
        dest = out / mode
        dest.mkdir()
        report = {}
        frames.clear()
        for k in order:
            m, x, _ = refs[k]
            if digest(RUN / 'inputs' / (k + '.npz')) != m['hash']:
                raise ValueError(f'{k} changed after input verification')
            r = torch.tensor(x, device=e.device)
            quat = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
            e.initial[0] = torch.tensor(np.r_[x[0, :3], quat, x[0, 12:]], device=e.device)
            start = len(frames)
            if mode == 'clear':
                # Restore the original initial condition immediately after the unscored step.
                tmp = e.initial.clone()
                tmp[:, 2] += 1.
                e.reset(states=tmp)
                t = e.step(r[0:1, 18:49] / e.scale, min_height=.70)
                assert float(t['contact'].abs().max()) < 1.e-6
                frames.pop()
            path = dest / (k + '.pt')
            evaluate(e, net.bind(r, e.frame), r, 3, path)
            tr = torch.load(path, weights_only=True, map_location='cpu')
            s0 = tr['s'][0].clone()
            if (s0[0, 3:7] * e.initial[0, 3:7].cpu()).sum() < 0:
                s0[:, 3:7] *= -1
            assert torch.allclose(s0, e.initial.cpu(), atol=1.e-5, rtol=0)
            s = tr['s1'][:, 0].numpy()
            n = len(s)
            assert n == len(frames) - start and np.isfinite(s).all()
            d = np.linalg.norm(s[:, :2] - x[1:n+1, :2], axis=-1)
            err = np.rad2deg(abs(s[:, 13:44] - x[1:n+1, 18:49]))
            q = float(err.mean())
            term = bool(tr['term'].any())
            assert term or n == 180
            fail = []
            if term or n != 180:
                fail.append('termination')
            if q > 10 or d.mean() > .15 or np.quantile(d, .95) > .30:
                fail.append('tracking')
            speed = None if term else float(np.linalg.norm(s[-60:, 7:9], axis=-1).mean())
            if speed is not None and (speed > .05 or d[-1] > .05):
                fail.append('finish')
            report[k] = dict(name=m['name'], label=k, start=start, steps=n, planned=180, terminated=term,
                             active_steps=120, active_done=n > 120 or (n == 120 and not term),
                             q_deg=q, xy_m=float(d.mean()), p95_m=float(np.quantile(d, .95)), last_z=float(s[-1, 2]),
                             active_q_deg=float(err[:120].mean()), active_xy_m=float(d[:120].mean()),
                             last_xy_m=float(d[-1]), hold_mps=speed, passed=not fail, fail=fail,
                             ref_hash=m['hash'], original_hash=m['original_hash'],
                             mobile=bool(getattr(net, 'mix', True)), trace=digest(path))
            print('TEST', version, mode, k, n, round(q, 2), round(100 * float(d.mean()), 2), fail, flush=True)
            save(dest / 'progress.json', report)
        if digest(cp) != plan['sha256'] or digest(RUN / 'inputs/manifest.json') != plan['manifest']:
            raise ValueError('Frozen inputs changed during evaluation')
        poses = torch.stack(frames).cpu().numpy()
        assert np.isfinite(poses).all()
        np.savez(dest / 'actual.npz', poses=poses, names=e.links)
        save(dest / 'result.json', dict(**plan, mode=mode, metrics=report, poses=digest(dest / 'actual.npz')))
        print('DONE', version, mode, sum(m['passed'] for m in report.values()),
              'dance', sum(min(m['steps'], 120) for m in report.values()), 'total', len(frames), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=('U43', 'U42', 'U3'))
    parser.add_argument('--check-only', action='store_true', help='Validate inputs without Kit or file writes')
    args = parser.parse_args()
    if args.check_only:
        from dancefix_results import prepare_plan
        plan, _ = prepare_plan(args.version, RUN)
        print('PASS', args.version, plan['manifest'], plan['motion_hashes'])
        return
    out = RUN / args.version
    out.mkdir(exist_ok=False)
    (out / 'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0', disable_viewport_updates=True, limit_cpu_threads=2)).app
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
