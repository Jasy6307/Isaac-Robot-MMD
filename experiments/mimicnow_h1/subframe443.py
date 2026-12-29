"""Read-only U443 selection, 4x FK and conservative broadphase before FCL."""
from prep443 import U, HERE, Path, np, digest, save, read
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import time
import fcl
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation, Slerp
import torch
from src.u4_ik import rig, fk, tensor
from release443 import select

OUT = U/'subframes'
STAMP = {f: digest(HERE/f) for f in ('subframe443.py', 'src/u4_ik.py', 'src/kinematics.py',
                                    'configs/anon_v4.json', 'src/u4_check.py')}


def geometric_overlap(i, j, h, objects, forms):
    # FCL reports a witness depth which may be large for near-crossed capsules.
    # Independently compute closest distance of axes/boxes before adding radii.
    radii, bases, centers = [], [], []
    for k in (i, j):
        _, rot, pos = objects[k]
        g = forms[k]
        radii.append(g.get('radius', 0.))
        centers.append(pos[h])
        if g['kind'] == 'Capsule':
            bases.append(rot[h, :, 2:] * (.5*g['height']))
        else:
            bases.append(rot[h] * (.5*np.asarray(g['dims_usd'])))
    a, b = bases
    delta = centers[1] - centers[0]
    if not sum(radii):
        # Two boxes: signed SAT overlap on face and edge cross-product axes.
        cross = np.cross(a.T[:, None], b.T[None]).reshape(-1, 3)
        axes = np.vstack((a.T, b.T, cross))
        lengths = np.linalg.norm(axes, axis=1)
        axes = axes[lengths > 1.e-12]/lengths[lengths > 1.e-12, None]
        overlap = abs(axes@a).sum(1)+abs(axes@b).sum(1)-abs(axes@delta)
        return float(1000*overlap.min())
    res = lsq_linear(np.column_stack([a, -b]), delta, bounds=(-1., 1.), tol=1.e-12)
    assert res.success
    return float(1000*(sum(radii) - np.linalg.norm(res.fun)))


def scan(path):
    with np.load(path, allow_pickle=False) as f:
        x = f['x'][:-60].astype(float)
        old = f['collision_mm']
    t = np.arange(len(x))
    tau = np.arange(4*len(x)-3)/4
    y = np.column_stack([np.interp(tau, t, a) for a in x.T])
    y[:, 3:12] = Slerp(t, Rotation.from_matrix(x[:, 3:12].reshape(-1, 3, 3)))(tau).as_matrix().reshape(-1, 9)
    y[::4] = x
    p, r, *_ = fk(*(tensor(a) for a in (y[:, :3], y[:, 3:12].reshape(-1, 3, 3),
                                        y[:, 12:15], y[:, 15:18], y[:, 18:49], y[:, 49:])))
    p, r = p.numpy(), r.numpy()
    c = np.array(rig['usd_to_h1'])
    labels, bounds, objects, forms = [], [], [], []
    for j, name in enumerate(fk.names):
        for geom in rig['bodies'][name]['colliders']:
            local = c @ np.asarray(geom['usd_local_matrix'])[:3]
            pos = p[:, j] + r[:, j] @ local[:, 3]
            if geom['kind'] == 'Cube':
                shape = fcl.Box(*geom['dims_usd'])
                ori = r[:, j] @ c
                half = abs(ori) @ (np.array(geom['dims_usd'])/2)
            else:
                assert geom['kind'] == 'Capsule' and geom['axis'] == 'Z'
                shape = fcl.Capsule(geom['radius'], geom['height'])
                ori = r[:, j] @ local[:, :3]
                half = geom['radius'] + abs(ori[:, :, 2]) * (.5*geom['height'])
            labels.append(name)
            forms.append(geom)
            objects.append((fcl.CollisionObject(shape), ori, pos))
            bounds.append((pos-half-.0001, pos+half+.0001))
    ignore = {tuple(sorted(pair)) for pair in rig['filtered_pairs']}
    req = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)
    pairs = candidates = 0
    hits, overlaps, depth = {}, {}, np.zeros(len(tau))
    for i, j in combinations(range(len(labels)), 2):
        if tuple(sorted([labels[i], labels[j]])) in ignore:
            continue
        pairs += 1
        lo, hi = bounds[i]
        a, b = bounds[j]
        ids = np.flatnonzero(((lo <= b) & (a <= hi)).all(1))
        candidates += len(ids)
        for h in ids:
            for k in (i, j):
                obj, rot, pos = objects[k]
                obj.setTransform(fcl.Transform(rot[h], pos[h]))
            result = fcl.CollisionResult()
            if fcl.collide(objects[i][0], objects[j][0], req, result):
                mm = 1000*max(v.penetration_depth for v in result.contacts)
                depth[h] = max(depth[h], mm)
                if mm > 0:
                    pair = labels[i]+'/'+labels[j]
                    hits.setdefault(pair, []).append([float(tau[h]), float(mm)])
                    overlaps.setdefault(pair, []).append([float(tau[h]), geometric_overlap(i, j, h, objects, forms)])
    assert pairs == 87
    np.testing.assert_allclose(depth[::4], old, rtol=1.e-5, atol=1.e-4)
    sub = tau != np.floor(tau)
    bad = sub & (depth > 1)
    return dict(samples=len(tau), pairs=pairs, candidates=candidates, frames=len(x),
                integer_mm=float(old.max()), intermediate_mm=float(depth[sub].max()),
                above_1mm=tau[bad].tolist(), hits=hits, geometric_overlap_mm=overlaps)


def job(args):
    key, meta = args
    file = OUT/(key+'.json')
    sha = meta['ref_hash']
    path = Path(meta['path'])
    assert digest(path) == sha
    if file.exists():
        cached = read(file)
        if cached['ref_hash'] == sha and cached['scripts'] == STAMP:
            return key, cached
    detail = dict(ref_hash=sha, version=meta['run'], scripts=STAMP, **scan(path))
    save(file, detail)
    if detail['above_1mm']:
        print('DANGER', key, meta['run'], detail['intermediate_mm'], detail['above_1mm'],
              list(detail['hits']), flush=True)
    return key, detail


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    data = read(U/'sources.json')
    order, candidates, missing, replacements = select(data)
    picks = {k: candidates[k] for k in order.values()}
    ranked = sorted(picks.items(), key=lambda item: -item[1]['qa']['max_depth_mm'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        found = dict(pool.map(job, ranked))
    bad = {k: v['intermediate_mm'] for k, v in found.items() if v['above_1mm']}
    result = dict(count=len(found), missing=missing, replacements=replacements, bad=bad,
                  scripts=STAMP, select=digest(HERE/'release443.py'),
                  samples=sum(v['samples'] for v in found.values()),
                  candidates=sum(v['candidates'] for v in found.values()),
                  definitions='0.25/0.50/0.75, linear translation and joint angles, slerp root. '
                              'Full native and appended braking samples. Excludes 60 held repeats. '
                              'AABB with 0.1 mm margin, FCL on overlapping boxes, 87 eligible pairs. '
                              'Integer-frame depths checked against stored reference. Discrete primitive tests only.',
                  geometric_check='For each FCL hit only. Capsule radii minus segment/box distance, '
                                  'or box SAT overlap. Used as cross-check, not in place of FCL gate.',
                  results={k: {f: v for f, v in x.items() if f not in ('hits', 'scripts', 'geometric_overlap_mm')}
                           for k, x in found.items()})
    save(OUT/'summary.json', result)
    print('DONE', len(found), len(bad), bad, 'seconds', time.perf_counter()-start, flush=True)


if __name__ == '__main__':
    main()
