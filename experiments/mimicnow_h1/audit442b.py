"""Recheck all five U4.4.2b runs on CPU after accept442b has written plan.json."""
from pathlib import Path

import torch

import audit44 as original
from accept442b import (GROUPS, HERE, REPETITIONS, REVIEW, TAGS, bank44, checkpoint_info,
                        configure_dashboard, digest, inputs, model_for, read, require, save)
from eval44 import groups as aggregate
from src.kinematics import Kinematics
from src.robot import load


def validate_plan(folder):
    plan = read(folder/'plan.json')
    expected = inputs()
    require(read(folder/'protocol.json') == expected == {k: plan[k] for k in expected},
            'Locked inputs, protocol or dependencies changed')
    require(tuple(plan['files']) == TAGS == tuple(plan['items']), 'Trial order changed')
    require(original.REPS == REPETITIONS and original.GROUPS == GROUPS, 'Scoring protocol changed')
    require(all(list(plan['items'][tag]) == plan['clips'] for tag in TAGS), 'Motion archives changed')
    require(checkpoint_info(plan) == plan['training'], 'Checkpoint metadata mismatch')
    return plan


def check_run(folder, tag, plan, bank, meta, fk, paired, baseline):
    dest = folder/tag
    summary = read(dest/'summary.json')
    record = plan['files'][tag]
    require(summary['model'] == record['sha256'] and summary['raw'] == digest(dest/'raw.npz'),
            f'{tag} checkpoint or raw trace mismatch')
    require(list(summary['items']) == list(meta), f'{tag} order')
    raw, errors = original.raw_data(dest/'raw.npz', bank, len(meta), paired)
    actor = model_for(tag, record, 'cpu')
    errors.update(original.replay(actor, bank, raw))
    stats, movies = {}, {}
    for j, (key, info) in enumerate(meta.items()):
        item = summary['items'][key]
        x = bank(j, torch.arange(int(bank.lengths[j])+1))[:, :80].numpy()
        stats[key] = original.score(key, info, x, raw['roots'][:, j::len(meta)],
                                    raw['qerr'][:, j::len(meta)], item)
        if key in plan['clips']:
            require(plan['items'][tag][key] == item['movie'], f'{tag} {key} plan vs summary')
            movies[key] = original.movie(dest/(key+'.npz'), j, x, raw, stats[key], item['movie'], fk)
        else:
            require('movie' not in item, f'{tag} unexpected archive {key}')
    groups = original.compare(stats, baseline if baseline is not None else stats, summary['scores'])
    print(tag, 'max cmd %.3g rad' % errors['replay_rad'],
          ' '.join('%s %.2f%%' % (k, 100*g['macro']['rate']) for k, g in groups.items()), flush=True)
    return dict(checkpoint=summary['model'], raw=summary['raw'], summary=digest(dest/'summary.json'),
                groups=groups, errors=errors, items=stats, movies=movies)


def difference(before, after):
    """Count switches at identical positions, including changes within majority ties."""
    result = original.compare(after, before, aggregate(after, before))
    for name, group in result.items():
        switches = {}
        for k in before:
            if before[k]['group'] != name:
                continue
            a, b = before[k]['outcomes'], after[k]['outcomes']
            if a != b:
                switches[k] = dict(lost=[i for i, v in enumerate(a) if v and not b[i]],
                                   gained=[i for i, v in enumerate(a) if not v and b[i]])
        group['paired'] = dict(lost=sum(len(v['lost']) for v in switches.values()),
                               gained=sum(len(v['gained']) for v in switches.values()), items=switches)
    return result


@torch.inference_mode()
def audit(folder=REVIEW):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    plan_hash = digest(folder/'plan.json')
    plan = validate_plan(folder)
    bank, meta = original.references(folder, plan)
    fk = Kinematics(load())
    paired, runs = {}, {}
    for tag in TAGS:
        base = runs['U43']['items'] if tag != 'U43' else None
        runs[tag] = check_run(folder, tag, plan, bank, meta, fk, paired, base)
    pairs = [('CS', 'CL'), ('CS', 'pilot'), ('CS', 'full'), ('CL', 'pilot'),
             ('CL', 'full'), ('pilot', 'full')]
    comparisons = {a+'_'+b: difference(runs[a]['items'], runs[b]['items']) for a, b in pairs}
    require(digest(folder/'plan.json') == plan_hash and plan == validate_plan(folder),
            'Inputs changed during audit')
    return dict(verified=True, script=digest(Path(__file__)), plan=plan_hash,
                shared_audit=digest(Path(original.__file__)), eval_script=digest(HERE/'eval44.py'),
                lock_sha256=plan['selection'], target=plan['target'], training=plan['training'],
                policies=len(runs), clips=len(meta), repetitions=REPETITIONS,
                trajectories=len(meta)*REPETITIONS*len(runs), references=meta,
                checked_movies=sum(len(r['movies']) for r in runs.values()),
                cache=digest(folder/'cache/meta.json'), runs=runs, comparisons=comparisons,
                definitions=dict(
                    baseline='runs compare with U43 measured in the same session. comparisons A_B use A as baseline.',
                    first='Replica 0 per motion. Each clip uses its own matched world origins.',
                    majority='At least 8/16, including ties. Paired replica indices are zero-based.',
                    macro='Mean per-motion pass fraction. Drops and gains counted separately.',
                    termination='First z below min(reference z - 0.20 m, 0.70 m), including that step.',
                    score='XY mean <= .15 m, P95 <= .30 m, joint MAE <= 10 deg, mean horizontal speed '
                          'over the final 60 steps <= .05 m/s, last XY <= .05 m, no termination.',
                    replay='CPU float32 first replica pre-clipping requests from recorded states.',
                    limitations='Replicas 1-15 use recorded root and qerr, no full-state replay. '
                                'Movie forces checked only for shape and finiteness. No physics rerun.'))


if __name__ == '__main__':
    result = audit()
    save(REVIEW/'audit.json', result)
    configure_dashboard()
    bank44.event('note', 'review', f"CPU 核对完成 · {result['trajectories']:,} 条轨迹，"
                                   f"{result['checked_movies']} 份实测姿态归档")
    print('VERIFIED', result['trajectories'], 'trajectories', result['checked_movies'],
          'takes', REVIEW/'audit.json', flush=True)
