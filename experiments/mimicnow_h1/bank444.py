"""U4.4.4a/b. Build or verify the CPU feature bank, independent of Isaac Kit.

Run bank444.py once to pack, then bank444.py --verify for exhaustive readback.
load(device) returns the same Bank interface and an ordered metadata dict.
The t -> t+1 transition is native for t < native_steps, appended for
native_steps <= t < steps and held for steps <= t < bank.lengths[k].
"""
from pathlib import Path
import argparse
import numpy as np

from bank44 import Bank, HERE, ROOT, create, digest, features, read, save

U = ROOT / 'U443'
L = U / 'library'
OUT = ROOT / 'U444/bank'
GROUPS = ('old', 'fix', 'base', 'tilt', 'twist', 'new')
LOCKS = {
    'library/seal.json': '81136b98dd29565fb10bd05969317743732757e439597d295276c7a2901dbf8b',
    'factor/results.json': 'c118b2fa7c4cd040ec09fe3e6ea3e417b5147133e1e4a4f99e85308ba14d93ef',
    'eval/audit.json': '590bd029f26cc4f00f90d0a2157fdd47752c8222e3235a385ad18978d7e23351',
}


def check(ok, key):
    if not ok:
        raise ValueError(f'U444 reference check failed: {key}')


def manifest():
    """Derive slots from sealed split membership, never from measured pilot scores."""
    for f, h in LOCKS.items():
        check(digest(U/f) == h, f)
    seal = read(L/'seal.json')
    for f, h in seal['inputs'].items():
        check(digest(U/f) == h, f)
    check((seal['controls'], seal['physics'], seal['hold']) == (30, 120, 60), 'clock')
    audit = read(U/'eval/audit.json')
    pairs = read(U/'factor/results.json')
    check(audit['verified'] and audit['model'] == pairs['model'] == seal['frozen_model']
          and audit['plan'] == digest(U/'eval_plan.json')
          and audit['summary'] == digest(U/'eval/summary.json'), 'teacher')
    for f, h in read(U/'eval/summary.json')['dependencies'].items():
        check(digest(HERE/f) == h, f)
    plan = read(U/'eval_plan.json')
    lib = read(L/'manifest.json')
    split = read(L/'split.json')
    old = split['retained']
    pilot = [k for k, v in lib.items() if v['pilot']]
    check(len(old) == 87 and len(pilot) == 24 and set(pilot) <= set(split['train'])
          and read(L/'training_ids.json') == old + split['train']
          and sorted(sum(split.values(), [])) == sorted(lib)
          and len({lib[k]['original']['sha256'] for k in old + pilot}) == 111,
          'allowlist')
    check(all(list(pairs['inputs'][g]) == pilot for g in ('base', 'tilt', 'twist', 'both')),
          'pilot channels')
    meta = {}
    for group in GROUPS:
        retained = group in ('old', 'fix')
        for k in old if retained else pilot:
            key = group + '_' + k
            ref = lib[k]
            source = ref['original']['sha256']
            check(ref['group'] == ('retained' if retained else 'train')
                  and not ref['qa']['warnings'], key)
            teacher = False
            native = ref['native_steps']
            tail = ref['qa']['tail_steps']
            if group == 'old':
                info = plan[key]
                previous = read(Path(info['path']).parent/'manifest.json')[k]
                scores = audit['items'][key]
                check(previous['original']['sha256'] == source and not previous['qa']['warnings']
                      and info['ref_hash'] == ref['previous_hash'] == previous['ref_hash']
                      == scores['ref_hash'] and scores['group'] == 'old_retained', key)
                # Preserve original timing, including C03's 92 steps vs 120 after repair.
                native, tail = previous['steps'], 0
                teacher = scores['pass_rate'] >= .5
            elif group in ('fix', 'new'):
                info = plan[key]
                check(info['ref_hash'] == ref['ref_hash'] and info['group'] == ref['group'], key)
                if group == 'new':
                    check(pairs['inputs']['both'][k]['ref_hash'] == info['ref_hash'], key)
            else:
                info = pairs['inputs'][group][k]
                control = read(Path(info['path']).with_suffix('.json'))
                check(info['group'] == group and not info['warnings'] and not control['qa']['warnings']
                      and control['ref_hash'] == info['ref_hash'] and control['source'] == source
                      and control['seed_hash'] == ref['previous_hash']
                      and 'r' + str(control['mode']) == ref['method']
                      and control['steps'] == ref['steps'] and control['qa']['tail_steps'] == tail, key)
            check(digest(Path(info['path'])) == info['ref_hash'], key)
            meta[key] = dict(id=k, group=group, name=ref['name'], source=source,
                             hash=info['ref_hash'], path=info['path'], teacher=teacher,
                             native_steps=native, tail_steps=tail, steps=native + tail, hold_steps=60)
    check(len(meta) == 270 and [k for k in old if not meta['old_'+k]['teacher']] == ['A17'],
          'teacher subset')
    return meta


def block(row):
    with np.load(row['path'], allow_pickle=False) as data:
        x = data['x'].astype('f', copy=False)
    check(x.shape == (row['steps'] + 61, 80) and np.isfinite(x).all()
          and (x[-61:] == x[-1]).all(), row['path'])
    if row['group'] not in ('old', 'fix'):
        # The base IK may have a tiny nonzero twist even without BVH orientation.
        check((np.abs(x[:, [9, 10]]).max() > .01) == (row['group'] in ('tilt', 'new'))
              and (np.abs(x[:, [33, 46]]).max() > .01) == (row['group'] in ('twist', 'new')),
              row['path'])
    data = features(x)
    check(np.isfinite(data).all() and np.array_equal(data[:, :80], x), row['path'])
    return data


def load(device):
    meta = manifest()
    index = read(OUT/'training.json')
    check(index['locks'] == LOCKS and index['meta'] == meta and index['ids'] == list(meta)
          and index['index'] == digest(OUT/'meta.json')
          and index['data'] == read(OUT/'meta.json')['sha256']
          and read(OUT/'meta.json')['lengths'] == [m['steps']+61 for m in meta.values()],
          'bank order, length or checksum')
    return Bank.load(OUT, device), meta


def main(verify):
    import torch
    torch.set_num_threads(2)
    if not verify:
        meta = manifest()
        rows = [block(m) for m in meta.values()]
        OUT.parent.mkdir(exist_ok=True)
        create(OUT, rows)
        save(OUT/'training.json', dict(schema='u444.1', ids=list(meta), meta=meta, locks=LOCKS,
             data=digest(OUT/'packed.npy'), index=digest(OUT/'meta.json'),
             teacher=[k for k, m in meta.items() if m['teacher']]))
    bank, meta = load('cpu')
    for i, (k, m) in enumerate(meta.items()):
        t = torch.arange(int(bank.lengths[i]) + 1)
        check(np.array_equal(bank(i, t).numpy(), block(m)), k)
    stats = {}
    for group in GROUPS:
        items = [m for m in meta.values() if m['group'] == group]
        stats[group] = dict(slots=len(items), **{key: sum(m[key] for m in items)
                            for key in ('native_steps', 'tail_steps', 'hold_steps', 'teacher')})
    result = dict(verified=True, slots=len(meta), distinct_sources=len({m['source'] for m in meta.values()}),
                  groups=stats, all_rows=list(bank.data.shape), data=digest(OUT/'packed.npy'),
                  training=digest(OUT/'training.json'), script=digest(Path(__file__)))
    if verify:
        check(read(OUT/'audit.json') == result, 'audit')
    else:
        save(OUT/'audit.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
