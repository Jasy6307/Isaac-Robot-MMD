"""Cross-check the sealed U44pilot references against their local BVH recordings, on CPU."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch

import cmu4_source
import style4_source
from ground43 import contacts
from src.kinematics import Kinematics
from src.motion_library import digest, validate
from src.robot import load
from src.spec import convert
from src.u4_check import audit
from src.u4_ik import select, smooth, norm, unit, zrot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/'output/mimicnow_h1'
FULL = ROOT.parent/'mocap_full_20261229'
PILOT = ROOT/'U44pilot'
FK = Kinematics(load())


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def raw_source(key, m, task, candidate, cuts):
    code, recorded = task['code'], task['source']
    ds = recorded['dataset']
    file = FULL/'bvh'/ds/(code+'.bvh')
    cache = FULL/candidate['归一化相对路径']
    check(digest(file) == candidate['SHA256'] == m['original']['sha256'] == recorded['sha256'], key+' BVH')
    check(candidate['源信号提示'] == '' and candidate['新片段复核候选'] == 'True' and
          candidate['动作库'] == ds and candidate['爱音初筛'] == '通过', key+' source QA')
    check(cache == FULL/recorded['norm'] and digest(cache) == m['input_hash'] == recorded['norm_sha256'],
          key+' normalized path or digest')
    if ds == 'CMU':
        p, h, ground, n = cmu4_source.parse(file.read_bytes())
        first, stop, stride, fps = 1, n, 4, 120
    else:
        style, move = code.rsplit('_', 1)
        first, stop = (int(cuts[style][move+suffix]) for suffix in ('_START', '_STOP'))
        p, h, n, ground = style4_source.decode(file, first, stop)
        stride, fps = 2, 60
    check(fps == int(candidate['源帧频']) == recorded['fps'] and n == recorded['raw_frames'] and
          (first, stop, stride) == (recorded['start'], recorded['stop'], recorded['step']), key+' sampling')
    idx = np.arange(first, stop, stride)
    with np.load(cache) as data:
        check(np.array_equal(idx, data['source_indices']) and np.array_equal(p, data['p']) and
              np.array_equal(h, data['heights']) and np.allclose(ground, recorded['floor_m']), key+' BVH decode')
    start, steps = select(p, h)
    check(start == task['start'] == m['start'] == int(candidate['选段起点30Hz']) and
          steps == m['steps'] == 120, key+' window')
    window = slice(start, start+steps+1)
    check(int(idx[start]) == int(candidate['选段原始起点']) and
          int(idx[start+steps]) == int(candidate['选段原始末帧含']), key+' frame window')
    return p[window], h[window], [int(idx[start]), int(idx[start+steps])]


def check_trajectory(k, m, p, h, fields):
    file = PILOT/(k+'.npz')
    check(m == read(PILOT/(k+'.json')) and digest(file) == m['ref_hash'], k+' release digest')
    with np.load(file) as obj:
        data = dict(obj)
    check(set(data) == fields, k+' NPZ schema')
    x = data['x']
    check(x.shape == (181, 80) and x.dtype == np.float32 and np.isfinite(x).all()
          and (x[-61:] == x[-1]).all() and not x[-1, 12:18].any() and not x[-1, 49:].any(), k+' hold')
    contact, q = validate(x)
    check(np.array_equal(contact, data['contact']) and q['sole_min_m'] >= -1.e-5, k+' contact')
    # Reconstruct source targets without reading the previous fit's QA values.
    p = smooth(p, 1.2)
    legs = norm(p[:, [3, 10]]-p[:, [4, 11]]) + norm(p[:, [4, 11]]-p[:, [5, 12]])
    scale = .794/np.median(legs)
    yaw = smooth(np.unwrap(np.arctan2(p[:, 10, 0]-p[:, 3, 0], p[:, 3, 1]-p[:, 10, 1])), 1.)
    p = (p-p[0, 0]*[1, 1, 0]) @ zrot(yaw[0])*scale
    h = h*scale
    check(np.array_equal(data['original_heights'], h) and np.array_equal(data['heights'], h)
          and np.array_equal(data['legacy_adjusted'], data['adjusted_heights']), k+' source heights')
    stance, _, drift, flight, _ = contacts(p, h, True)
    check(np.array_equal(stance, data['planned_stance']) and np.array_equal(flight, data['flight']) and
          np.allclose(drift, data['floor_drift'], atol=1e-8), k+' support diagnostics')
    pelvis = p[:, 0].copy()
    pelvis[:, 2] += .0494+.08705-(p[:, [5, 12], 2]-smooth(np.maximum(0., h-.008), .65)).min(1)
    pelvis[:, 2] = smooth(pelvis[:, 2], 1.3)
    arm = .215*unit(p[:, [8, 15]]-p[:, [7, 14]])+.205*unit(p[:, [9, 16]]-p[:, [8, 15]])
    tensor = torch.tensor(x, dtype=torch.float64)
    pos, rot, _, _ = FK(tensor[:, :3], tensor[:, 3:12].reshape(-1, 3, 3), tensor[:, 12:15],
                        tensor[:, 15:18], tensor[:, 18:49], tensor[:, 49:])
    check(data['names'].tolist() == FK.names and np.allclose(data['bones'], pos.numpy()), k+' FK')
    poses = data['poses']
    matrix = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(rot.shape)
    check(np.allclose(convert(torch.tensor(poses[..., :3])).numpy(), pos.numpy(), atol=1.e-6) and
          np.allclose(convert(torch.tensor(matrix), 'rotation').numpy(), rot.numpy(), atol=1.e-6),
          k+' recorded link transformations')
    links = lambda part: [FK.names.index(side+'_'+part) for side in ('left', 'right')]
    actual = pos[:121, links('wrist_deviation')].numpy()-pos[:121, links('shoulder_yaw')].numpy()
    q.update(wrist_rms_cm=float(np.sqrt(np.mean(norm(actual-arm)**2))*100),
             root_shift_cm=float(norm(x[:121, :3]-pelvis).max()*100))
    rerun = dict(data)
    audit(rerun, q)
    for field in ('id_ok', 'collision_mm', 'sole', 'com'):
        check(np.allclose(data[field], rerun[field], atol=1e-9), k+' '+field)
    for field, value in q.items():
        saved = m['qa'][field]
        check(saved == value if isinstance(value, dict) or field == 'warnings'
              else np.allclose(saved, value, atol=1e-5), k+' QA '+field)
    check(not q['warnings'], k+' QA failure')
    return data, q


def ranges(data):
    x = data['x'][:121].astype(float)
    v = np.diff(x[:, :2], axis=0)*30
    speed = norm(v)
    yaw = np.degrees(np.unwrap(np.arctan2(x[:, 6], x[:, 3])))
    front = (v*x[:-1, [3, 6]]).sum(1)
    side = (v*x[:-1, [4, 7]]).sum(1)
    heights = data['sole'][..., 2].min(2)
    return dict(mean_mps=float(speed.mean()), peak_mps=float(speed.max()), path_m=float(speed.sum()/30),
                min_forward_mps=float(front.min()), max_forward_mps=float(front.max()),
                max_lateral_mps=float(abs(side).max()), max_brake_0p5_mps=float((speed[:-15]-speed[15:]).max()),
                yaw_span_deg=float(np.ptp(yaw)), yaw_rate_peak_deg_s=float(abs(np.diff(yaw)).max()*30),
                max_foot_height_cm=float(heights.max()*100), min_foot_peak_mm=float(heights.min(1).max()*1000),
                both_above_2mm=int((heights.min(1)>.002).sum()), both_above_1cm=int((heights.min(1)>.01).sum()),
                source_flight_frames=int(data['flight'].sum()), forearm_deg=float(np.degrees(abs(x[:, [33, 46]])).max()),
                tilt_deg=float(np.degrees(np.arccos(x[:, 11].clip(-1, 1))).max()))


def main():
    torch.set_num_threads(1)
    files = read(PILOT/'seal.json')
    for f, sha in files.items():
        check(digest(PILOT/f) == sha, f)
    split, bank, plan = [read(PILOT/f) for f in ('split.json', 'manifest.json', 'plan.json')]
    check(split == plan['split'] and list(bank) == list(plan['tasks']) == split['train']+split['test']
          and len(split['train']) == 12 and len(split['test']) == 6, 'Split mismatch')
    legacy = [m for name in ('U43dev', 'U43extra', 'U43blind')
              for m in read(ROOT/name/'manifest.json').values()]
    previous = {m['original']['sha256'] for m in legacy}
    old_groups = {Path(m['source']).stem.split('_')[0] for m in legacy}
    full_history = {sha for rows in read(ROOT/'U43split/unique.json').values() for sha in rows.values()}
    fresh = {m['original']['sha256'] for m in bank.values()}
    groups = [{Path(bank[k]['source']).stem.split('_')[0] for k in split[part]} for part in ('train', 'test')]
    check(len(fresh) == 18 and len(previous) == 91 and fresh.isdisjoint(full_history | previous)
          and groups[0].isdisjoint(groups[1]) and old_groups.isdisjoint(groups[0] | groups[1]), 'Source overlap')
    with (FULL/'candidates.csv').open(encoding='utf-8-sig') as f:
        candidates = {(q['动作库'], q['编号']): q for q in csv.DictReader(f)}
    with (FULL/'metadata/100STYLE/Frame_Cuts.csv').open(encoding='utf-8-sig') as f:
        cuts = {q['STYLE_NAME']: q for q in csv.DictReader(f)}
    with np.load(ROOT/'U43extra/A01.npz') as sample:
        fields = set(sample.files)
    checks = {}
    for k, m in bank.items():
        task = plan['tasks'][k]
        candidate = candidates[m['original']['dataset'], task['code']]
        p, h, idx = raw_source(k, m, task, candidate, cuts)
        data, qa = check_trajectory(k, m, p, h, fields)
        coverage = ranges(data)
        checks[k] = dict(source=task['code'], name=m['name'], original_frames_inclusive=idx,
                         split='train' if k in split['train'] else 'test', qa=qa, coverage=coverage,
                         source_sha256=m['original']['sha256'], reference_sha256=m['ref_hash'])
        print(k, task['code'], round(coverage['peak_mps'], 3), round(coverage['yaw_span_deg'], 1), flush=True)
    summary = {}
    for part, keys in {**split, 'all': list(bank)}.items():
        rows = [checks[k] for k in keys]
        summary[part] = dict(clips=len(keys), active_steps=120*len(keys), hold_steps=60*len(keys),
            total_id_frames=sum(r['qa']['id_frames'] for r in rows),
            feasible_frames=sum(round(r['qa']['id_frames']*r['qa']['id_feasible']) for r in rows),
            above_2mm=sum(r['coverage']['both_above_2mm'] for r in rows),
            above_1cm=sum(r['coverage']['both_above_1cm'] for r in rows),
            yaw_over_90=[k for k in keys if checks[k]['coverage']['yaw_span_deg']>90],
            speed_over_1=[k for k in keys if checks[k]['coverage']['peak_mps']>1])
    report = dict(seal_sha256=digest(PILOT/'seal.json'), script_sha256=digest(Path(__file__)),
                  legacy_count=len(previous), historical_distinct=len(full_history), source_overlap=0,
                  original_frames='inclusive, zero based', checks=checks, summary=summary)
    target = PILOT/'audit.json'
    if target.exists():
        check(read(target) == report, 'Existing audit changed. Preserve the earlier report.')
    else:
        with target.open('x', encoding='utf8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(target, summary['all'])


if __name__ == '__main__':
    main()
