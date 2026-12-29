"""Single-CPU cross-split source-window audit, independent of IK and policy outputs.

Run with python -B experiments/mimicnow_h1/duplicate443.py. No filtering,
training or simulator. Only creates output/mimicnow_h1/U443/duplicates.json.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '1'

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import csv
import re
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parents[2] / 'output'
ROOT = BASE / 'mimicnow_h1/U443'
LIB = BASE / 'mocap_full_20261229'
FRAMES = 41
SWAP = np.r_[0:3, 10:17, 3:10, 17]
FLIP = np.array([1., -1., 1.])
STATIC = dict(pose_m=.025, translation_m=.045, turn_deg=5.)
STRICT = dict(pose_m=.028, dynamic_ratio=.35, translation_m=.07, turn_deg=5.)
REVIEW = dict(pose_m=.055, dynamic_ratio=.70, translation_m=.15, turn_deg=12.)


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rotate(x, yaw):
    a = np.cos(yaw)
    b = np.sin(yaw)
    i, j, k = np.moveaxis(x, -1, 0)
    return np.stack((a*i+b*j, a*j-b*i, k), axis=-1)


def features(p):
    lengths = norm(p[:, [3, 10]] - p[:, [4, 11]]) + norm(p[:, [4, 11]] - p[:, [5, 12]])
    scale = .794 / np.median(lengths)
    if not .55 < scale < 1.6 or not np.isfinite(p).all():
        raise ValueError('Bad scale or marker data')
    lateral = p[:, 3] - p[:, 10]
    yaw = np.unwrap(np.arctan2(-lateral[:, 0], lateral[:, 1]))
    local = rotate(p[:, 1:]-p[:, :1], yaw[:, None]) * scale
    root = (p[:, 0] - p[0, 0]) * scale
    grid = np.linspace(0., len(p)-1, FRAMES)
    low = grid.astype(int)
    high = np.minimum(low+1, len(p)-1)

    def interpolate(x):
        return x[low] + (x[high]-x[low])*(grid-low).reshape((-1,)+(1,)*(x.ndim-1))

    return interpolate(local), interpolate(root), interpolate(yaw)


def read(key, d):
    row = d['row']
    raw = (LIB / row['归一化相对路径']).read_bytes()
    if sha256(raw).hexdigest() != d['input_hash']:
        raise ValueError('Normalized input changed for '+key)
    start = d['start']
    end = start + d['steps'] + 1
    with np.load(BytesIO(raw), allow_pickle=False) as npz:
        indices = npz['source_indices'][start:end]
        p = npz['p'][start:end].astype('<f8')
    if (p.shape != (d['steps']+1, 18, 3) or int(indices[0]) != d['first']
            or int(indices[-1]) != d['last']):
        raise ValueError('Selected window mismatch for '+key)
    return p


def mean_square(x):
    return np.sum(x*x, axis=-1).reshape(len(x), -1).mean(axis=1)


def distance(x, y):
    """All-pairs mean squared Euclidean distance per marker, in float64."""
    a = np.ascontiguousarray(x.reshape(len(x), -1))
    b = np.ascontiguousarray(y.reshape(len(y), -1))
    d = np.sum(a*a, axis=1)[:, None]+np.sum(b*b, axis=1)[None, :] - 2*(a@b.T)
    return np.maximum(d, 0.) * x.shape[-1] / a.shape[1]


def match(all_features):
    # Column (j) is the mirrored candidate when flip=1. Enforce a single
    # time offset for pose, world travel and heading. No wraparound.
    local, root, yaw = all_features
    n = len(local)
    best = np.full((n, n), np.inf)
    metrics = {k: np.zeros((n, n)) for k in (
        'pose', 'motion', 'ratio', 'path', 'turn', 'flip', 'offset')}
    for offset in sorted(range(-6, 7), key=abs):
        i = slice(max(0, -offset), FRAMES-max(0, offset))
        j = slice(max(0, offset), FRAMES-max(0, -offset))
        u, v = local[:, i], local[:, j]
        a, b = yaw[:, i], yaw[:, j]
        x = centered(rotate(root[:, i], a[:, :1]))
        y = centered(rotate(root[:, j], b[:, :1]))
        da = centered(a)[:, :, None]
        db = centered(b)[:, :, None]
        energy = (mean_square(centered(u))[:, None]+mean_square(centered(v))[None, :])/2
        for flip in (False, True):
            w = v[:, :, SWAP[1:]-1] * FLIP if flip else v
            pose = distance(u, w)
            # Mean-square identity avoids another full marker multiplication.
            motion = np.maximum(0., pose - distance(u.mean(1), w.mean(1)))
            path = distance(x, y*FLIP if flip else y)
            turn = distance(da, -db if flip else db)
            score = pose + .25*motion + .0625*path + .04*turn
            changed = score < best
            best[changed] = score[changed]
            for key, value in (('pose', pose), ('motion', motion), ('path', path),
                               ('turn', turn), ('ratio', motion / np.maximum(energy, .01**2))):
                metrics[key][changed] = np.sqrt(value[changed])
            metrics['flip'][changed] = int(flip)
            metrics['offset'][changed] = offset
    return np.sqrt(best), metrics


def selftest(p):
    # Identity, a mirrored translated clip, a rigidly rotated copy and
    # a copy played at half speed with the same normalized timeline.
    altered = rotate(p, np.array(.62)) + np.array([3., -1., .05])
    mirror = altered[:, SWAP] * FLIP
    slow = np.empty((len(p)*2-1, 18, 3))
    slow[::2], slow[1::2] = p, (p[1:]+p[:-1])/2
    clips = [p, mirror, altered, slow]
    score, m = match(tuple(np.stack(x) for x in zip(*map(features, clips))))
    if not (score[:3, :3].max() < 1.e-6 and score.max() < .002
            and m['flip'][0, 1] and not m['flip'][0, 2]):
        raise ValueError('Synthetic mirror / rigid transform test failed')
    return float(score.max())


def limits(m, t):
    return ((m['pose'] <= t['pose_m']) & (m['ratio'] <= t['dynamic_ratio']) &
            (m['path'] <= t['translation_m']) & (m['turn'] <= np.deg2rad(t['turn_deg'])))


def main():
    out = ROOT / 'duplicates.json'
    if out.exists():
        raise FileExistsError(out)
    raw = (ROOT / 'sources.json').read_bytes()
    data = json.loads(raw)
    keys = list(data)
    if len(keys) != 469:
        raise ValueError('Unexpected size of source plan')
    records = []
    all_features = []
    exact = defaultdict(list)
    source = defaultdict(list)
    families = defaultdict(list)
    # Follow propose.py's subject aliases and mirrored style families,
    # including copies of the same BVH filed under multiple CMU numbers.
    alias = defaultdict(set)
    motions = (LIB / 'motions.csv').read_bytes()
    for r in csv.DictReader(motions.decode('utf-8-sig').splitlines()):
        alias[r['SHA256']].add(r['编号'].split('_')[0])
    merged = {g: min(gs) for gs in alias.values() if len(gs)>1 for g in gs}
    for key, d in data.items():
        p = read(key, d)
        if not records:
            control = selftest(p)
        row = d['row']
        name = row['编号']
        g = name.split('_')[0]
        g = merged.get(g, g)
        family = 'cmu'+g if g.isdecimal() else re.sub('Left|Right', 'Side', g).replace(
            'LegsApart', 'WideLegs').replace('AntiClock', 'Clock')
        if d.get('family', family) != family:
            raise ValueError('Family mismatch for '+key)
        source[row['SHA256']].append(key)
        exact[sha256(p.tobytes()).hexdigest()].append(key)
        families[family].append(key)
        all_features.append(features(p))
        records.append(dict(key=key, group=d['group'], purpose='train' if d['group']=='retained' else d['group'],
                            reserve=key.startswith('X'), name=name, family=family, steps=d['steps']))
    local, root, yaw = tuple(np.stack(x) for x in zip(*all_features))
    sigma = np.sqrt(mean_square(centered(local)))
    travel = np.sqrt(mean_square(centered(root)))
    turning = np.rad2deg(yaw.std(axis=1))
    static = ((sigma < STATIC['pose_m']) & (travel < STATIC['translation_m']) &
              (turning < STATIC['turn_deg']))
    for a, b, c, d, r in zip(sigma, travel, turning, static, records):
        r.update(pose_sigma_cm=round(100*a, 3), root_sigma_cm=round(100*b, 3),
                 yaw_sigma_deg=round(c, 3), near_static=bool(d))
    score, m = match((local, root, yaw))
    purpose = np.array([r['purpose'] for r in records])
    group = np.array([r['group'] for r in records])
    reserve = np.array([r['reserve'] for r in records])
    active = ~(static[:, None] | static[None, :])
    cross = purpose[:, None] != purpose[None, :]
    group_cross = group[:, None] != group[None, :]
    main_set = ~(reserve[:, None] | reserve[None, :])
    upper = np.triu(np.ones_like(cross), 1)
    strict = limits(m, STRICT)
    review = limits(m, REVIEW)

    def pair(i, j):
        return dict(a=keys[i], b=keys[j], group_a=group[i], group_b=group[j],
                    source_a=records[i]['name'], source_b=records[j]['name'],
                    mirrored=bool(m['flip'][i, j]), b_offset_steps=int(m['offset'][i, j]),
                    score_cm=round(100*score[i, j], 4), pose_rms_cm=round(100*m['pose'][i, j], 4),
                    motion_rms_cm=round(100*m['motion'][i, j], 4), dynamic_ratio=round(m['ratio'][i, j], 4),
                    root_rms_cm=round(100*m['path'][i, j], 4), yaw_rms_deg=round(np.rad2deg(m['turn'][i, j]), 4),
                    near_static=bool(not active[i, j]), cross_purpose=bool(cross[i, j]),
                    reserve=bool(not main_set[i, j]), strict=bool(strict[i, j]), review=bool(review[i, j]))

    def closest(mask, count=None):
        i, j = np.nonzero(mask & upper)
        return [pair(i[q], j[q]) for q in np.argsort(score[i, j])[:count]]

    def counts(mask):
        base = upper & mask
        return dict(total=int(base.sum()), near_static_pairs=int((base & ~active).sum()),
                    dynamic_pairs=int((base & active).sum()), strict=int((base & active & strict).sum()),
                    review_including_strict=int((base & active & review).sum()))

    def repeated(groups):
        return [g for g in groups.values() if len(g)>1]

    by_group = {}
    for a, b in combinations(sorted(set(group)), 2):
        mask = ((group[:, None]==a) & (group[None, :]==b))
        mask = mask | mask.T
        by_group[a+'-'+b] = dict(**counts(mask), nearest=closest(mask & active, 5))
    nearest = []
    for i in range(len(keys)):
        j = np.where(active[i] & cross[i])[0]
        if len(j):
            nearest.append(pair(i, j[score[i, j].argmin()]))
    report = dict(
        schema='U443.source-neighbours.v1', sources_sha256=sha256(raw).hexdigest(),
        motions_csv_sha256=sha256(motions).hexdigest(),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), selftest_max_m=control,
        selection_changed=False, n=len(keys), groups=dict(Counter(group)),
        method=dict(
            input='Original 18-marker p only. Source cut includes both endpoints. No synthesized stop or hold.',
            split='retained and train share purpose. historical, validation, blind remain distinct. X denotes reserves.',
            normalization='0.794 m leg, heading-local 17 markers, separate centered root and unwrapped yaw.',
            samples=FRAMES, offset_steps=[-6, 6], mirror='swap left/right and invert lateral and yaw',
            distance='score^2 = pose^2 + .25*motion^2 + .0625*root^2 + .04*yaw_rad^2 (RMS metres)',
            dynamic_ratio='Centered local marker difference RMS / pooled temporal deviation, floor 1 cm.',
            isolation='Near-static thresholds apply to temporal RMS. Screen active pairs separately.',
            near_static_thresholds=STATIC, strict_thresholds=STRICT, review_thresholds=REVIEW,
            limits='Heuristic review only. No nonlinear time warping, short subclip matching, finger or axial twist comparison.'),
        source_sha_duplicates=repeated(source), exact_selected_p_duplicates=repeated(exact),
        same_family_cross_purpose=[g for g in repeated(families) if len({
            'train' if data[k]['group']=='retained' else data[k]['group'] for k in g})>1],
        near_static=[r for r in records if r['near_static']],
        total=counts(upper), cross=counts(cross), cross_without_reserves=counts(cross & main_set),
        cross_original_groups=counts(group_cross), group_pairs=by_group,
        strict_cross=closest(active & cross & strict), review_cross=closest(active & cross & review),
        nearest_cross=closest(active & cross, 25), nearest_main_cross=closest(active & cross & main_set, 25),
        nearest_static_cross=closest(~active & cross, 15), nearest_each=nearest,
        records=records)
    if raw != (ROOT / 'sources.json').read_bytes():
        raise ValueError('Plan changed during scan')
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    with out.open('x', encoding='utf8') as f:
        f.write(encoded+'\n')
    print('groups', report['groups'], 'near_static', [r['key'] for r in report['near_static']])
    print('cross', report['cross'], 'main', report['cross_without_reserves'])
    print('source duplicates', report['source_sha_duplicates'], 'exact', report['exact_selected_p_duplicates'])
    print('cross-family', report['same_family_cross_purpose'])
    for r in report['nearest_cross'][:8]:
        print(r['a'], r['b'], r['source_a'], r['source_b'], r['mirrored'], r['score_cm'], r['dynamic_ratio'])


if __name__ == '__main__':
    main()
