"""U4.3.1/U4.3.2, two independent forward passes and one verified common PhysX trial."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO / 'output/mimicnow_h1'
CP = ROOT / 'U43/U4.3.pt'


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def write(file, obj):
    file.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan(e05=False):
    """Freeze every input used in the inactive path. The active balance module is not exercised."""
    import numpy as np
    from src.motion_library import MotionLibrary
    freeze = read(ROOT / 'U43/freeze.json')
    pinned = {REPO / name: value for name, value in freeze['inference_files'].items()}
    pinned.update({CP: freeze['sha256'], HERE / 'u43_eval.py': freeze['script'],
                   ROOT / 'U43blind/seal.json': freeze['seal_sha256']})
    pinned.update({ROOT / 'U43split' / name: h for name, h in freeze['split'].items()})
    for name in ['accept432.py', 'src/u432.py', 'configs/h1.yaml', 'configs/anon_v4.json',
                 'configs/anon_h1_symmetric.usda']:
        pinned[HERE / name] = digest(HERE / name)
    for name in ['U43/freeze.json', 'U43eval/result.json']:
        pinned[ROOT / name] = digest(ROOT / name)
    base = read(ROOT / 'U43eval/result.json')
    require(base['sha256'] == freeze['sha256'], 'U43eval checkpoint changed')
    groups = {}
    motions = {}
    raw = set()
    for tag, subdir, count, seal in [('dev', freeze['refs_folder'], 54, 'manifest'),
                                     ('new', 'U43blind', 16, 'blind_sha256'),
                                     ('extra', 'U43extra', 21, 'extra')]:
        folder = ROOT / subdir
        pinned[folder / 'manifest.json'] = freeze[seal]
        if tag != 'new':
            pinned[folder / 'seal.json'] = digest(folder / 'seal.json')
        pinned[folder / 'library/library.json'] = read(folder / 'seal.json')['library']
        lib = MotionLibrary(folder / 'library')
        metas = read(folder / 'manifest.json')
        keys = sorted(metas, key=lambda k: ('CSDNEP'.index(k[0]), k)) if tag == 'dev' else sorted(metas)
        require(len(keys) == count and set(keys) == set(lib.clips), tag + ' set changed')
        groups[tag] = keys
        for k in keys:
            m = metas[k]
            file = folder / (k+'.npz')
            pinned[file] = m['ref_hash']
            require((tag == 'new' or not m['qa']['warnings']) and
                    m['ref_hash'] == base['metrics'][k]['ref_hash'], k+' reference')
            raw.add(m['original']['sha256'])
            x = lib.get(k)[0].copy()
            with np.load(file) as f:
                require(np.array_equal(x, f['x']) and x.shape == (m['steps']+61, 80), k+' library')
            motions[k] = (m, x)
    require(len(raw) == len(motions) == 91 and list(motions) == list(base['metrics']), 'Order or sources')
    if e05:
        groups = {'dev': ['E05']}
        motions = {'E05': motions['E05']}
    files = {f.relative_to(REPO).as_posix(): h for f, h in pinned.items()}
    verify(files)
    return dict(checkpoint=str(CP), sha256=freeze['sha256'], refs_folder=freeze['refs_folder'],
                refs_sha256=freeze['manifest'], blind_sha256=freeze['blind_sha256'], extra_sha256=freeze['extra'],
                versions=['U431', 'U432'], physics_hz=120, control_hz=30, envs=1,
                groups=groups, files=files, e05_only=e05), motions


def verify(files):
    for name, h in files.items():
        require(digest(REPO / name) == h, 'Hash changed: '+name)


class Pair:
    def __init__(self, models, ref, frame, key):
        self.key = key
        self.actors = [m.bind(ref.clone(), frame) for m in models]
        self.commands = [[], []]
        self.check()

    def check(self):
        require(self.actors[0] is not self.actors[1] and all(not a.active for a in self.actors),
                self.key+' inactive actors required')

    def __call__(self, state, row):
        import torch
        self.check()
        a, b = [actor(state.clone(), row.clone()).clone() for actor in self.actors]
        self.check()
        require(a.dtype == b.dtype == torch.float32 and a.shape == b.shape == (1, 31)
                and torch.isfinite(a).all() and torch.equal(a.view(torch.int32), b.view(torch.int32)),
                f'{self.key} raw command mismatch at control step {len(self.commands[0])+1}')
        self.commands[0].append(a)
        self.commands[1].append(b)
        return a

    def proof(self, n):
        import torch
        self.check()
        require(all(len(c) == n for c in self.commands), self.key+' forward count')
        hashes = [sha256(torch.cat(c).cpu().numpy().tobytes()).hexdigest() for c in self.commands]
        require(hashes[0] == hashes[1], self.key+' digest mismatch')
        return dict(active=[False, False], forwards=[n, n], bitwise_equal_steps=n,
                    action_sha256=hashes, physics_steps=4*n)


def metrics(k, tag, start, m, x, tr):
    import numpy as np
    from src.motion_library import geometry
    from src.u42 import foot_diagnostics
    s = tr['s1'][:, 0].numpy()
    n = len(s)
    d = np.linalg.norm(s[:, :2]-x[1:n+1, :2], axis=-1)
    err = np.rad2deg(abs(s[:, 13:44]-x[1:n+1, 18:49]))
    q = float(err.mean())
    terminated = bool(tr['term'].any())
    fail = []
    if terminated or n != len(x)-1:
        fail.append('termination')
    if q > 10 or d.mean() > .15 or np.quantile(d, .95) > .30:
        fail.append('tracking')
    speed = None if terminated else float(np.linalg.norm(s[-60:, 7:9], axis=-1).mean())
    if speed is not None and (speed > .05 or d[-1] > .05):
        fail.append('finish')
    a = m['steps']
    incline = np.rad2deg(np.arccos((1-2*(s[:, 4]**2+s[:, 5]**2)).clip(-1, 1)))
    sole = tr['sole'][:, 0].numpy()
    force = tr['contact'][:, 0, :, :, 2].mean(1).numpy()
    mask = (force[1:] > 5) & (force[:-1] > 5)
    speedfoot = np.linalg.norm(np.diff(sole[..., :2], axis=0), axis=-1).mean(-1)*30
    foot = foot_diagnostics(tr, x, geometry(x)[2])
    return dict(**foot, name=m['name'], label=k, steps=n, planned=len(x)-1, active_steps=a,
        completed_active=n>a or (n==a and not terminated), terminated=terminated,
        q_deg=q, xy_m=float(d.mean()), p95_m=float(np.quantile(d, .95)), last_z=float(s[-1, 2]),
        active_q_deg=float(err[:a].mean()), active_xy_m=float(d[:a].mean()), min_z=float(s[:, 2].min()),
        sub70=int((s[:, 2] < .70).sum()), hold_mps=speed, passed=not fail, fail=fail, ref_hash=m['ref_hash'],
        mobile=True, flip=False, video_start=start, video='Anon_H1_U432_'+tag+'.mp4',
        last_xy_m=float(d[-1]), peak_tilt_deg=float(incline.max()), last_tilt_deg=float(incline[-1]),
        no_support=int((force.max(1) < 5).sum()), contact_speed_mps=float(speedfoot[mask].mean()) if mask.any() else None)


def run(out, e05=False):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from src.physx_env import H1PhysX
    from src.lower_validation import evaluate
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    info, motions = plan(e05)
    write(out/'plan.json', info)
    from src.u432 import U431, U432
    models = (U431(CP, 'cuda:0'), U432(CP, 'cuda:0'))
    frames = []

    class Recorded(H1PhysX):
        def step(self, *args, **kw):
            kw['min_height'] = min(.70, float(self.ref[len(frames)+1, 2])-.20)
            transition = super().step(*args, **kw)
            pose = self.robot.get_link_transforms()[0].clone()
            pose[:, :3] -= self.origins[0]
            frames.append(pose)
            return transition

    e = Recorded(1)
    require(e.substeps == 4 and abs(e.dt*120-1) < 1.e-8, 'Clock changed')
    records, proofs = {}, {}
    for tag, keys in info['groups'].items():
        start = 0
        for k in keys:
            m, x = motions[k]
            e.ref = x
            ref = torch.tensor(x, device=e.device)
            quat = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
            e.initial[0] = torch.tensor(np.r_[x[0, :3], quat, x[0, 12:]], device=e.device)
            path = out/(k+'.pt')
            poses_file = out/(k+'.npz')
            frames.clear()
            pair = Pair(models, ref, e.frame, k)
            evaluate(e, pair, ref, 3, path)
            tr = torch.load(path, weights_only=True, map_location='cpu')
            s0 = tr['s'][0].clone()
            if (s0[0, 3:7] * e.initial[0, 3:7].cpu()).sum() < 0:
                s0[:, 3:7] *= -1
            require(torch.allclose(s0, e.initial.cpu(), atol=1.e-5, rtol=0), k+' reset')
            poses = torch.stack(frames).cpu().numpy()
            n = len(poses)
            require(n == len(tr['s1']) and np.isfinite(poses).all() and torch.isfinite(tr['s1']).all(), k+' states')
            np.savez(poses_file, poses=poses, names=e.links)
            proofs[k] = dict(**pair.proof(n), trace_sha256=digest(path), poses_sha256=digest(poses_file))
            r = records[k] = metrics(k, tag, start, m, x, tr)
            start += r['planned']
            print('TRIAL', tag, k, n, r['planned'], round(r['q_deg'], 2), round(r['xy_m'], 3), r['fail'], flush=True)
            write(out/(tag+'_progress.json'), {j: records[j] for j in keys if j in records})
        verify(info['files'])
        print('GROUP', tag, sum(records[k]['passed'] for k in keys), '/', len(keys), flush=True)
    write(out/'result.json', dict(**info, metrics=records, proof=proofs))
    print('DONE', len(records), 'shared trials', sum(q['steps'] for q in records.values()), 'verified steps', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run')
    cli.add_argument('--e05', action='store_true', help='Independent E05-only reset check in its own run')
    args = cli.parse_args()
    require(args.run.isidentifier(), 'Invalid run name')
    out = ROOT / args.run
    out.mkdir(exist_ok=False)
    (out/'pid.txt').write_text(str(os.getpid()))
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0', disable_viewport_updates=True, limit_cpu_threads=2)).app
    code = 1
    try:
        run(out, args.e05)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
