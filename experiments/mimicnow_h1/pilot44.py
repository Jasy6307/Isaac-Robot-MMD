"""Small source-disjoint CPU pilot. Never reads policy weights, evaluations or simulator output."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'output/mimicnow_h1'
FULL = ROOT.parent / 'mocap_full_20261229'
OUT = ROOT / 'U44pilot'

# Fixed before fitting. No partner/prop is simulated for gestures captured with a partner/prop.
TRAIN = [('06_10', '运球步伐与转向'), ('14_10', '擦窗动作'), ('14_24', '指挥与挥手'),
         ('18_08', '交谈手势'), ('86_08', '行走与伸展组合'), ('Crouched_FW', '屈膝前行'),
         ('KarateChop_FW', '劈掌前行'), ('Robot_SW', '机械式侧步'), ('Flapping_BW', '摆臂后退'),
         ('PigeonToed_FW', '内八字前行'), ('WiggleHips_SW', '摆髋侧行'), ('ShieldedRight_BW', '右手格挡后退')]
TEST = [('29_01', '自然行走'), ('40_10', '等车与重心调整'), ('DragRightLeg_SW', '拖右腿侧移'),
        ('Swimming_FW', '划臂前行'), ('LegsApart_BW', '宽步后退'), ('InTheDark_FW', '摸索前行')]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


def selection():
    prior = [m for name in ('U43dev', 'U43extra', 'U43blind')
             for m in read(ROOT/name/'manifest.json').values()]
    used = {m['original']['sha256'] for m in prior}
    previous = {m['source'].split('_')[0] for m in prior}
    assert len(prior) == len(used) == 91
    tasks, split, subjects = {}, {}, {}
    for group, prefix, entries in [('train', 'R', TRAIN), ('test', 'V', TEST)]:
        split[group], subjects[group] = [], set()
        for i, (code, name) in enumerate(entries, 1):
            key = prefix+f'{i:02d}'
            subject = code.split('_')[0]
            ds = 'CMU' if subject.isdecimal() else '100STYLE'
            src = read(FULL/'source'/ds/(code+'.json'))
            qa = read(FULL/'qa'/ds/(code+'.json'))
            assert src['ok'] and qa['ok'] and qa['steps'] == 120 and not qa['metrics']['warnings']
            assert src['sha256'] == qa['sha256'] == digest(FULL/src['bvh'])
            assert src['norm_sha256'] == digest(FULL/src['norm'])
            assert src['sha256'] not in used and subject not in previous
            used.add(src['sha256'])
            subjects[group].add(subject)
            tasks[key] = dict(code=code, name=name, source=src, start=qa['start30'])
            split[group].append(key)
    assert subjects['train'].isdisjoint(subjects['test'])
    return tasks, split


def fit_one(task):
    import torch
    torch.set_num_threads(1)
    from src.u4_ik import fit, select, smooth
    from src.u4_check import audit
    from ground43 import contacts
    key, t = task
    src, name, code = t['source'], t['name'], t['code']
    with np.load(FULL/src['norm']) as data:
        p, h = data['p'], data['heights']
    start, count = select(p, h)
    assert (start, count) == (t['start'], 120)
    s = slice(start, start+count+1)
    arr, qa = fit(p[s], h[s])
    audit(arr, qa)
    assert not qa['warnings'], (key, qa['warnings'])
    stance, _, drift, flight, _ = contacts(smooth(p[s], 1.2)*qa['scale'], arr['heights'], True)
    arr.update(original_heights=arr['heights'], legacy_adjusted=arr['adjusted_heights'],
               planned_stance=stance, flight=flight, floor_drift=drift)
    path = OUT/(key+'.npz')
    with path.open('xb') as f:
        np.savez(f, **arr)
    cmu = src['dataset'] == 'CMU'
    subject = code.split('_')[0]
    source = code if cmu else code+'.bvh'
    cmu_url = 'https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/'
    url = (cmu_url+subject.zfill(3)+'/'+code+'.bvh' if cmu
           else 'https://zenodo.org/api/records/8127870/files/100STYLE.zip/content')
    original = dict(name=name, dataset=src['dataset'], source=source, subject=subject,
                    description=src['title'], url=url, sha256=src['sha256'], fps=30,
                    raw_fps=src['fps'], raw_frames=src['raw_frames'], frames=len(p),
                    first_frame=src['start'], stride=src['step'], normalized_sha256=src['norm_sha256'],
                    license='CMU Graphics Lab, NSF EIA-0196217. No direct data resale.' if cmu
                    else '100STYLE, Ian Mason, CC BY 4.0. Trimmed, downsampled and retargeted.')
    meta = dict(original=original, name=name, source=source, url=url, start=start, steps=count,
                input_hash=src['norm_sha256'], ref_hash=digest(path), qa=qa, previous_qa=read(
                    FULL/'qa'/src['dataset']/(code+'.json'))['metrics'],
                method='u4_ik.fit', mode='native30', support_diagnostics='ground43.contacts after fit')
    save(OUT/(key+'.json'), meta)
    print(key, code, round(qa['id_feasible'], 3), flush=True)
    return meta


def main():
    tasks, split = selection()
    OUT.mkdir(exist_ok=False)
    save(OUT/'plan.json', dict(split=split, tasks=tasks))
    with ProcessPoolExecutor(max_workers=5) as pool:
        bank = dict(zip(tasks, pool.map(fit_one, tasks.items())))
    for k, m in bank.items():
        assert digest(OUT/(k+'.npz')) == m['ref_hash']
        with np.load(OUT/(k+'.npz')) as a:
            assert a['x'].shape == (181, 80) and np.array_equal(a['x'][-60:], np.tile(a['x'][-1], (60, 1)))
    save(OUT/'split.json', split)
    save(OUT/'manifest.json', bank)
    save(OUT/'seal.json', {f: digest(OUT/f) for f in ('split.json', 'manifest.json', 'plan.json')})
    print('Released', len(bank), 'clips', flush=True)


if __name__ == '__main__':
    main()
