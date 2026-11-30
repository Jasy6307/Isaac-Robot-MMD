"""Train an isolated standing recovery policy from the original Anon checkpoint."""

import argparse
from pathlib import Path
import sys
import time

from training.push_pipeline import campaign as p

sys.path.insert(0,str(p.WORKERS))
from standing_seed import prepare
from shots import DIRECTION_LABEL, TRIAL_KEYS
from trials import read_batch


RECIPE = p.CONFIG/'standing_push.json'
LEVELS = (.20,.30,.35,.425,.525,.60,.70,.80,.90,1.0)


def measure_grids(work, source):
    for label, options in p.GRIDS.items():
        p.measure(work,label,source,levels=LEVELS,options=('--only','stand','--foot-loads',*options))


def profile(campaign, recipe, phase, teacher):
    configs = campaign.root/'profiles'
    configs.mkdir(exist_ok=True)
    path = configs/f'{phase["name"]}.json'
    p.write(path,{**recipe['training'],'train_retention_teacher_checkpoint':str(teacher),
                  'train_push_recovery':{**recipe['recovery'],**phase['recovery']}})
    return path


def fit_demos(campaign, source, grids):
    def fit(work):
        examples = []
        for label, seed, onsets in (('fit', 711, 12), ('holdout', 712, 8)):
            batch = work/label
            p.run(work,label,p.WORKERS/'search_standing_steps.py','--base',source,'--frontier',
                  *(grids/grid for grid in p.GRIDS),'--seed',seed,'--onsets',onsets,'--output',batch)
            examples.append(batch)
        if p.read(examples[0]/'report.json')['positive_frames'] < 250:
            extra = work/'fit_extra'
            p.run(work,'fit_extra',p.WORKERS/'search_standing_steps.py','--base',source,'--frontier',
                  *(grids/grid for grid in p.GRIDS),'--seed',713,'--onsets',16,'--output',extra)
            examples.insert(1,extra)
        if p.read(examples[-1]/'report.json')['positive_frames'] < 100:
            extra = work/'holdout_extra'
            p.run(work,'holdout_extra',p.WORKERS/'search_standing_steps.py','--base',source,'--frontier',
                  *(grids/grid for grid in p.GRIDS),'--seed',714,'--onsets',16,'--output',extra)
            examples[-1] = extra
        fixture = p.measure(work,'retention',source,levels=(.10,.20),
                            options=('--only','stand','--phases',16,'--rehearsal'))
        p.run(work,'imitation',p.WORKERS/'fit_lateral_demonstrations.py','--source',source,
              '--fit',*examples[:-1],'--holdout',examples[-1],'--retention',fixture,'--output',work/'model')
        fit_report = p.read(work/'model/fit.json')
        selected = min(fit_report['candidates'].values(),key=lambda candidate:candidate['holdout_error'])
        if selected['holdout_error'] >= fit_report['prior_holdout_error']:
            raise RuntimeError('The imitation fit did not improve held-out standing step actions')
        p.write(work/'selected.json',selected)
    return Path(p.read(campaign.stage('standing_demonstrations',fit)/'selected.json')['checkpoint'])


def metrics(folder):
    protocol, rows = read_batch(folder)
    levels = {}
    for level in protocol['levels_m_s']:
        chosen = [row for row in rows if row['impulse_m_s'] == level]
        levels[str(level)] = dict(total=len(chosen),recovered=sum(row['recovered'] for row in chosen),
            falls=sum(row['fell'] or row['precondition_fell'] for row in chosen),
            directions={name:sum(row['recovered'] for row in chosen if row['direction'] == name)
                        for name in protocol['direction_names']})
    return levels


def spatial_acceptance(work, source):
    tests = (('extended',0.,'impulse',(.525,.70,.80,.90)),
             ('up_25',25.,'impulse',(.30,.45,.525)),
             ('down_25',-25.,'impulse',(.30,.45,.525)),
             ('up_60',60.,'impulse',(.12,.20,.28)),
             ('down_60',-60.,'impulse',(.12,.20,.28)),
             ('lift',90.,'impulse',(.10,.20,.25)),
             ('press',-90.,'impulse',(.10,.20,.25)),
             ('hold_025',0.,'hold_025',(.35,.525,.70,.90)),
             ('hold_055',0.,'hold_055',(.35,.525,.70,.90)))
    report = {}
    for label, elevation, waveform, levels in tests:
        folder = p.measure(work,label,source,levels=levels,options=('--only','stand','--post-seconds',8.,
                           '--elevation-deg',elevation,'--force-profile',waveform,'--foot-loads'))
        protocol = p.read(folder/'protocol.json')
        report[label] = dict(elevation_degrees=elevation,waveform=waveform,
                             force_duration_seconds=len(protocol['force_substep_fractions'])/protocol['physics_hz'],
                             scores=metrics(folder))
    p.write(work/'acceptance.json',report)


def video_shots(base, candidate):
    pairs = list(zip(base,candidate,strict=True))
    if any(a[key] != b[key] for a,b in pairs for key in TRIAL_KEYS):
        raise ValueError('Unmatched original vs standing acceptance grids')
    shots = []
    for level,direction in ((.525,'front'),(.525,'back'),(.70,'left'),(.70,'right'),(.70,'back_left')):
        options = [(a,b) for a,b in pairs if a['impulse_m_s'] == level and a['direction'] == direction
                   and not a['precondition_fell'] and not b['precondition_fell']]
        a,b = max(options,key=lambda pair:pair[1]['recovered'])
        shots.append(dict(trial_id=int(a['trial_id']),title='站立补步与承重',
                          direction_cn=DIRECTION_LABEL[direction],impulse_m_s=level,
                          expected_recovery=[a['recovered'],b['recovered']]))
    return shots


def execute(campaign, baseline, calibration, recipe, num_envs, video):
    started = time.monotonic()
    original = calibration/'original'
    def seed_standing(work):
        protocol,_ = read_batch(original/'fixed')
        if protocol['inputs_sha256'] != p.checkpoint_inputs(baseline):
            raise ValueError('The original standing calibration does not match the training input')
        prepare(baseline,work/'model',protocol['dof_names'])
    seed = campaign.stage('seed_standing',seed_standing)/'model/policy_final.pt'
    phases = recipe['phases']
    source = seed
    timings = {}
    intermediate = {}
    for index, phase in enumerate(phases):
        name = phase['name']
        source = p.train(campaign,name,source,profile(campaign,recipe,phase,seed),
                         phase['iterations'],phase['seed'],num_envs,freeze=True)
        training = campaign.progress['stages'][name]
        lineage = p.read(campaign.root/training['directory']/'lineage.json')
        timings[name] = dict(iterations=phase['iterations'],online_seconds=lineage['timing']['training_seconds'],
                             wall_seconds=training['seconds'])
        report = campaign.stage(f'eval_{name}',lambda work:measure_grids(work,source))
        intermediate[name] = {grid:metrics(report/grid) for grid in p.GRIDS}
        print(f'STANDING_PHASE_READY {name}',flush=True)
        if index == 0:
            source = fit_demos(campaign,source,report)
    third = intermediate[phases[-1]['name']]
    totals = {level:sum(grid[level]['recovered'] for grid in third.values()) for level in ('0.525','0.7')}
    worst = {level:min(count for grid in third.values() for count in grid[level]['directions'].values()) for level in totals}
    passed = totals['0.525'] >= 116 and totals['0.7'] >= 103 and worst['0.7'] >= 6
    result = dict(checkpoint=str(source),checkpoint_inputs=p.checkpoint_inputs(source), num_envs=num_envs,
                  phases=timings,horizontal=intermediate,totals=totals,worst_direction=worst,
                  accepted=passed,calibration=str(calibration),video=None)
    p.write(campaign.root/'result.json',result)
    spatial = campaign.stage('spatial_acceptance',lambda work:spatial_acceptance(work,source))
    result['spatial'] = p.read(spatial/'acceptance.json')
    p.write(campaign.root/'result.json',result)
    if video:
        # The standing calibration included the same impulse grid and unforced lead-in.
        baseline_grid = campaign.stage('video_reference',lambda work:measure_grids(work,baseline))
        recording = campaign.stage('video',lambda work:p.make_video(
            work,dict(directory=str(baseline_grid),checkpoint=str(baseline)),
            dict(directory=str(report),checkpoint=str(source)),passed,levels=LEVELS,shot_selector=video_shots,
            candidate_label='三维站立恢复',measurement_options=('--only','stand','--foot-loads')))
        result['video'] = str(recording/'acceptance.mp4')
    result.update(elapsed_seconds=time.monotonic()-started,stage_seconds={
        name:row['seconds'] for name,row in campaign.progress['stages'].items()})
    p.write(campaign.root/'result.json',result)
    print(f'STANDING_FINAL {campaign.root/"result.json"} accepted={passed}',flush=True)
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=p.DEFAULT_BASE)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--num-envs',type=int,help=f'Parallel training environments (new run default: {p.DEFAULT_TRAIN_ENVS})')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--video',action=argparse.BooleanOptionalAction,default=True)
    args = parser.parse_args()
    root, baseline, calibration = (path.resolve() for path in (args.output,args.baseline,args.calibration))
    if args.resume and not (root/'progress.json').is_file():
        parser.error(f'No existing run at {root}')
    args.num_envs = p.training_num_envs(args.num_envs, root if args.resume else None)
    if args.num_envs < 1:
        parser.error('--num-envs must be positive')
    signature = p.inputs(baseline,record_video=args.video)
    for path in (Path(__file__),RECIPE,calibration/'result.json',p.SOURCE/'training/anon_standing_push.py'):
        signature[str(path)] = p.digest(path)
    signature.update(num_envs=args.num_envs,video=args.video)
    signature.update(p.rollout_signature(root if args.resume else None))
    if not args.resume:
        root.mkdir(parents=True,exist_ok=False)
    with p.exclusive_run(root):
        return execute(p.Campaign(root,signature,args.resume),baseline,calibration,p.read(RECIPE),args.num_envs,args.video)


if __name__ == '__main__':
    sys.exit(main())
