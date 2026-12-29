"""U4.4.3d frozen-L acceptance on variable-length H1 references, 16 matched origins.

eval443.py --plan PLAN.json --out NEW_DIRECTORY [--check-only]
audit443.py --out NEW_DIRECTORY  # independent CPU audit after Kit closes
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import traceback

import numpy as np

from bank44 import Bank, HERE, ROOT, digest, features, read, save


REVIEW = ROOT / 'U442b/review'
CHECKPOINT = ROOT / 'U442b/full/CL/policy0036.pt'
MODEL = 'ff64e963d48ecc867e41aad21eb1467111a5c1de9f5a283d5a6be4895d4b09be'
HISTORY = {
    'plan.json': 'a0efa849d19b7517dc9f2d7e0ba5b49d2396a7aceba3000cac7102b4a7bb3192',
    'audit.json': 'd6d888a345ed304093cb9fd943dcbac86db02ad044be60110b8bac95ca077ccc',
    'full/summary.json': '41657022aa301733af6bbf1cb25fbc054ad6b74a0b44168c193b4f77242d9b20',
    'full/raw.npz': '2d62faa90a7bc2aa9e651284e82923ce2b57c4d39d4157da01b7a8fd5df4ef6c',
}
WIDTH, REPS = 109, 16


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def frozen():
    require(__debug__, 'Run without -O to keep the original acceptance assertions')
    for f, expected in HISTORY.items():
        require(digest(REVIEW/f) == expected, f'Changed U442b history: {f}')
    history = read(REVIEW/'plan.json')
    require(history['files']['full'] == read(REVIEW.parent/'locked.json')['full']
            == dict(file=str(CHECKPOINT), sha256=MODEL) and digest(CHECKPOINT) == MODEL,
            'Expected the locked full CL checkpoint')
    deps = dict(history['dependencies'], **{'accept442b.py': history['script']})
    for f, expected in deps.items():
        require(digest(HERE/f) == expected, f'Changed U442b acceptance dependency: {f}')
    for f in ('src/kinematics.py', 'src/spec.py', 'src/robot.py', 'src/motion_library.py', 'eval443.py'):
        deps[f] = digest(HERE/f)
    return dict(model=MODEL, checkpoint=str(CHECKPOINT), dependencies=deps, historical=HISTORY,
                physics_hz=120, control_hz=30, hold_steps=60, width=WIDTH, repetitions=REPS,
                controller='U44.actor.command', training=history['training']['full'])


def historical():
    old = read(REVIEW/'full/summary.json')
    refs = read(REVIEW/'audit.json')['references']
    with np.load(REVIEW/'full/raw.npz', allow_pickle=False) as f:
        origins = f['origins']
    require(list(old['items']) == list(refs) and len(refs) == WIDTH and old['model'] == MODEL,
            'Historical reference order')
    require(origins.shape == (WIDTH*REPS, 3) and len(np.unique(origins, axis=0)) == WIDTH*REPS,
            'Historical origins')
    return refs, origins


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'Duplicate JSON key')
    return result


def reference(info):
    file = Path(info['path'])
    require(file.is_absolute() and digest(file) == info['ref_hash'], f'Reference mismatch: {file}')
    with np.load(file, allow_pickle=False) as f:
        x = f['x'].astype(np.float32)
    require(x.ndim == 2 and x.shape[1] == 80 and len(x) > 61 and np.isfinite(x).all(),
            f'Invalid H1 array: {file}')
    require((x[-60:] == x[-1]).all(), f'Final 60 steps must be held: {file}')
    return x


def load_plan(path, historical_refs):
    plan = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique)
    require(isinstance(plan, dict) and plan and len({k.casefold() for k in plan}) == len(plan),
            'Empty plan or case-insensitive filename collision')
    for key, info in plan.items():
        require(re.fullmatch(r'[\w-]+', key) and not Path(key+'.npz').is_reserved(), f'Unsafe ID: {key}')
        require(all(isinstance(info[s], str) and info[s] for s in ('path', 'ref_hash', 'group', 'name')),
                f'Missing metadata: {key}')
        if key.startswith('old_') and key[4:] in historical_refs:
            require(info['ref_hash'] == historical_refs[key[4:]]['hash'], f'Old input changed: {key}')
        reference(info)
    return plan


def pages(plan, historical_refs):
    """Same ID suffix => same 16 env indices, even across separate invocations."""
    slots = {k: i for i, k in enumerate(historical_refs)}
    batches = {}
    for key in plan:
        prefix, _, suffix = key.rpartition('_')
        if suffix in slots:
            j = slots[suffix]
        elif re.fullmatch(r'[A-Za-z]+\d+', suffix):
            j = (int(re.search(r'\d+$', suffix)[0]) - 1) % WIDTH
        else:
            j = int(hashlib.sha256(suffix.encode()).hexdigest(), 16) % WIDTH
        pool = batches.setdefault(prefix, [])
        if all(j in page for page in pool):
            pool.append({})
        next(page for page in pool if j not in page)[j] = key
    return [dict(sorted(page.items())) for pool in batches.values() for page in pool]


def pack(page, plan, device):
    blocks = {j: features(reference(plan[k])) for j, k in page.items()}
    # All slots are real environments. Duplicates only occupy unused slots and
    # are excluded from output, diagnostics and aggregate denominators.
    fallback = min(blocks, key=lambda j: len(blocks[j]))
    rows = [blocks.get(j, blocks[fallback]) for j in range(WIDTH)]
    meta = {page.get(j, f'#pad{j}'): plan[page.get(j, page[fallback])] for j in range(WIDTH)}
    data = np.concatenate(rows)
    require(np.isfinite(data).all(), 'Non-finite features')
    return Bank(data, list(map(len, rows)), device), meta


def measured(states):
    """Local H1 states [p,wxyz,v,w,q,dq] to the 80-column reference convention."""
    from scipy.spatial.transform import Rotation
    basis = Rotation.from_quat(states[:, [4, 5, 6, 3]]).as_matrix().reshape(-1, 9)
    return np.column_stack([states[:, :3], basis, states[:, 7:]]).astype(np.float32)


def diagnostics(x, roots, item):
    # A stopped trajectory contributes only its measured prefix. Finish
    # metrics have no value for a terminated replica, even at the last tick.
    delta = np.linalg.norm(roots[:, :, :2] - x[1:, None, :2], axis=2)
    speed = np.linalg.norm(roots[:, :, 7:9], axis=2)
    stopped = (roots[:, :, 2] < np.minimum(x[1:, None, 2] - np.float32(.20), np.float32(.70))).any(0)
    return dict(terminated=stopped.tolist(), xy_p95_m=[
        float(np.quantile(delta[:n, j], .95)) for j, n in enumerate(item['durations'])],
        last_xy_m=[float(delta[n-1, j]) for j, n in enumerate(item['durations'])],
        hold_mps=[None if stopped[j] else float(speed[-60:, j].mean()) for j in range(REPS)])


def groups(items):
    out = {}
    for group in dict.fromkeys(v['group'] for v in items.values()):
        rows = [v for v in items.values() if v['group'] == group]
        means = {f: float(np.mean([v[f] for v in rows])) for f in ('pass_rate', 'completed', 'xy', 'q')}
        out[group] = dict(count=len(rows), trajectories=len(rows)*REPS, **means,
                          majority=sum(v['pass_rate'] >= .5 for v in rows),
                          first=sum(v['at_origin'] for v in rows),
                          step_fraction=float(np.mean([v['steps']/v['planned'] for v in rows])),
                          first_failures=dict(Counter(f for v in rows for f in v['movie']['fail'])))
    return out


def export(folder, out, page_number, page, plan, raw, stats, origins):
    require(np.array_equal(raw['origins'], origins), 'Unmatched historical PhysX origins')
    items = {}
    for j, key in page.items():
        item = stats[key]
        ref = reference(plan[key])
        length, n = len(ref)-1, item['movie']['steps']
        require(length == item['planned'] and n == item['durations'][0], f'{key} timing')
        s = raw['states'][:n+1, j]
        with np.load(folder/(key+'.npz'), allow_pickle=False) as f:
            data = dict(f)
        data.update(x=measured(s), states=s, cmd=raw['cmd'][:n, j],
                    origins=raw['origins'][j::WIDTH], initial=raw['initial'][j::WIDTH],
                    roots=raw['roots'][:length, j::WIDTH], qerr=raw['qerr'][:length, j::WIDTH])
        file = out/(key+'.npz')
        with file.open('xb') as stream:
            np.savez(stream, **data)
        item['movie']['sha256'] = digest(file)
        item.update(page=page_number, slot=j, ref_hash=plan[key]['ref_hash'],
                    max_twist_deg=float(np.rad2deg(np.abs(ref[:, [33, 46]])).max()),
                    **diagnostics(ref, data['roots'], item))
        items[key] = item
    return items


def run(out, protocol, plan, batches, origins):
    import torch
    from accept442b import evaluate_one
    from src.parallel_h1 import ParallelH1
    from src.u44 import U44

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')

    class Recorded(ParallelH1):
        capture = None

        def state(self):
            z = super().state()
            if self.capture is not None:
                self.capture.append(z.clone())
            return z

    env = Recorded(WIDTH*REPS)
    require(env.substeps == 4 and abs(env.dt*120-1) < 1.e-7, 'Unexpected physics clock')
    require(np.array_equal(env.origins.cpu().numpy(), origins), 'Unmatched environment grid')
    actor = U44(CHECKPOINT, env.device).actor
    items = {}
    for i, page in enumerate(batches):
        bank, meta = pack(page, plan, env.device)
        with tempfile.TemporaryDirectory(dir=out, prefix='page_') as tmp:
            folder = Path(tmp)
            stats, _ = evaluate_one(env, actor, bank, meta, list(page.values()), folder)
            with np.load(folder/'raw.npz', allow_pickle=False) as f:
                raw = dict(f)
            items.update(export(folder, out, i, page, plan, raw, stats, origins))
            del raw, bank
        save(out/'progress.json', dict(pages=i+1, total_pages=len(batches), evaluated=len(items),
                                       total=len(plan), groups=groups(items)))
        print(f'PAGE {i+1}/{len(batches)}  {len(items)}/{len(plan)} clips', flush=True)
    require(frozen() == protocol and load_plan(out/'plan.json', historical()[0]) == plan,
            'Inputs changed during acceptance')
    items = {k: items[k] for k in plan}
    save(out/'summary.json', dict(**protocol, plan=digest(out/'plan.json'), pages=len(batches),
                                 groups=groups(items), items=items))
    print('COMPLETE', len(items)*REPS, 'trajectories', out/'summary.json', flush=True)


def check_only(plan, batches):
    import torch
    from src.u44 import U44
    from src.u41 import NA, obs

    torch.set_num_threads(2)
    with torch.inference_mode():
        actor = U44(CHECKPOINT, 'cpu').actor
        for page in batches:
            bank, meta = pack(page, plan, 'cpu')
            keys = torch.arange(WIDTH)
            row = bank(keys, 0)
            prev = row.new_zeros(WIDTH, NA)
            cmd, _ = actor.command(actor(obs(row[:, 80:155], row[:, :348], prev)), prev, bank(keys, 1))
            require(len(meta) == WIDTH and cmd.shape == (WIDTH, 31) and torch.isfinite(cmd).all(),
                    'Frozen actor failed CPU preflight')
    print('VERIFIED', len(plan), 'clips x', REPS, 'origins, page sizes', list(map(len, batches)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    protocol = frozen()
    refs, origins = historical()
    stamp = digest(args.plan)
    plan = load_plan(args.plan, refs)
    batches = pages(plan, refs)
    if args.check_only:
        check_only(plan, batches)
        return
    if not args.out:
        parser.error('--out is required unless --check-only')
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    (out/'pid.txt').write_text(str(os.getpid()), encoding='ascii')
    (out/'plan.json').write_bytes(args.plan.read_bytes())
    require(digest(out/'plan.json') == stamp, 'Changed plan')
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0', disable_viewport_updates=True,
                           limit_cpu_threads=2)).app
    status = 1
    try:
        run(out, protocol, plan, batches, origins)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    raise SystemExit(status)


if __name__ == '__main__':
    main()
