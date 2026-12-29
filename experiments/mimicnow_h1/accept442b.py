"""U4.4.2b paired acceptance in one headless Isaac session, after candidate lock.

Use --check-only for read-only CPU validation. The seven motion archives contain
measured PhysX poses, not video frames. No policy selection occurs here.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import traceback

import numpy as np

import bank44
from bank44 import HASH, HERE, ROOT, digest, read, save


RUN = ROOT/'U442b'
REVIEW = RUN/'review'
ARCHIVE = ROOT/'U44/review'
OLD_PLAN = '01e79bd47ddf9a8f178e294c463d5cf722debc2d17148b5b12498ae11ddc516a'
TAGS = ('U43', 'CS', 'CL', 'pilot', 'full')
ARMS = dict(CS='CS', CL='CL', pilot='CL', full='CL')
GROUPS = dict(old=75, new=12, blind=16, test=6)
REPETITIONS = 16


def require(value, message):
    if not value:
        raise ValueError(str(message))


def configure_dashboard():
    import dash44
    bank44.RUN = RUN
    template = HERE/'dash442b.html'
    if template.is_file():
        dash44.TEMPLATE = template


def inputs():
    require(__debug__, 'Run without -O to keep upstream integrity checks enabled')
    require(digest(ARCHIVE/'plan.json') == OLD_PLAN, 'Changed U4.4 acceptance manifest')
    old = read(ARCHIVE/'plan.json')
    require(old['repetitions'] == REPETITIONS and old['files']['U43']['sha256'] == HASH, 'Baseline')
    seal = ROOT/'U44pilot/seal.json'
    require(digest(seal) == old['pilot'] and all(digest(seal.parent/k) == v
            for k, v in read(seal).items()), 'Pilot source, split or holdouts changed')
    lock = RUN/'locked.json'
    lock_hash = digest(lock)
    locked = json.loads(lock.read_text(encoding='utf-8-sig'))
    require(locked['pilot']['sha256'] != locked['full']['sha256'], 'Duplicate locked checkpoint')
    files = {}
    for tag in TAGS:
        entry = locked[tag] if tag in ('pilot', 'full') else old['files'][tag]
        f = Path(entry['file'])
        require(f.is_absolute() and digest(f) == entry['sha256'], f'{tag} checkpoint {f}')
        files[tag] = dict(file=str(f), sha256=entry['sha256'])
    require(digest(lock) == lock_hash, 'Lock changed during validation')
    code = ('bank44.py', 'eval44.py', 'src/u44.py', 'src/u43.py', 'src/u41.py', 'src/u42.py',
            'src/parallel_h1.py', 'src/physx_env.py', 'configs/h1.yaml', 'configs/anon_v4.json')
    return dict(files=files, selection=lock_hash, target='full', previous_plan=OLD_PLAN,
                pilot=old['pilot'], clips=old['clips']+['A01'], repetitions=REPETITIONS,
                layouts=dict(reference=['U43', 'CS', 'CL'], capacity=['CL', 'pilot', 'full']),
                physics_hz=120, control_hz=30, script=digest(Path(__file__)),
                dependencies={name: digest(HERE/name) for name in code})


def checkpoint_info(plan):
    import torch
    info = {}
    for tag in TAGS:
        record = plan['files'][tag]
        file = Path(record['file'])
        cp = torch.load(file, map_location='cpu', weights_only=True)
        require(digest(file) == record['sha256'] and cp['nobs'] == 283, f'{tag} checkpoint')
        if tag == 'U43':
            require(cp['schema'] == 'u43.1', tag)
            info[tag] = dict(schema=cp['schema'], size='S')
        else:
            require(cp['schema'] == 'u44.1' and cp['parent'] == HASH and cp['step'] == 36
                    and cp['method'] + cp['size'] == ARMS[tag], f'{tag} actor lineage or step')
            require((cp['n'] > 8192 if tag == 'full' else cp['n'] == 8192)
                    and cp['step_size'] == cp['n']*24, f'{tag} training batch')
            require(cp['pilot'] == 'U44pilot' and cp['recipe']['seal'] == plan['pilot'],
                    f'{tag} training data changed')
            config = cp['recipe']['config']
            info[tag] = {k: cp[k] for k in ('schema', 'step', 'method', 'size', 'n', 'step_size',
                                               'seed', 'actor_params', 'params', 'run')}
            info[tag].update(lr=config['lr'], distill=config['distill'])
        del cp
    return info


def model_for(tag, record, device):
    from src.u43 import U43
    from src.u44 import U44
    file = Path(record['file'])
    actor = (U43 if tag == 'U43' else U44)(file, device).actor
    require(digest(file) == record['sha256'], f'{tag} checkpoint changed while loading')
    return actor


def check_meta(meta):
    m = len(meta)
    require(Counter(a['group'] for a in meta.values()) == GROUPS and m == 109
            and len({a['source'] for a in meta.values()}) == m, 'Incorrect groups or overlapping sources')


def preflight(plan):
    import torch
    torch.set_num_threads(2)
    info = checkpoint_info(plan)
    refs, meta = bank44.source('U44pilot', held=True)
    check_meta(meta)
    require(all(k in meta for k in plan['clips']), 'Missing movie reference')
    maximum = max(float(np.rad2deg(abs(x[:, [33, 46]])).max()) for x in refs)
    require(maximum <= 1., 'A guarded reference entered standard trials')
    with torch.inference_mode():
        for tag, record in plan['files'].items():
            model = model_for(tag, record, 'cpu')
            y = model(torch.zeros(1, 283))
            require(y.shape == (1, 15) and torch.isfinite(y).all(), tag)
    print('INPUTS VERIFIED', list(info), GROUPS, 'x', REPETITIONS, 'max twist', maximum)


def evaluate_one(env, model, bank, meta, keep, dest):
    import torch
    from eval44 import evaluate
    m = len(meta)
    commands = []
    send = model.command

    def capture(action, prev, row):
        cmd, u = send(action, prev, row)
        commands.append(cmd[:m].clone())
        return cmd, u

    model.command = capture
    env.capture = []
    try:
        items = evaluate(env, model, bank, meta, keep, dest)
        # Discard only the elevated clearing step, retain the actual reset at index zero.
        require(len(env.capture) == len(commands)+2 == int(bank.lengths.max())+2, 'Capture length')
        states = torch.stack(env.capture[1:])
    finally:
        env.capture = None
        del model.command
    require(torch.isfinite(states).all(), 'Non-finite acceptance states')
    ids = torch.arange(env.count, device=env.device) % m
    lengths = bank.lengths[ids]
    qerr = torch.stack([(z[:, 13:44]-bank(ids, lengths.clamp_max(i))[:, 18:49]).abs().mean(-1).rad2deg()
                        for i, z in enumerate(states[1:], 1)])
    raw = dest/'raw.npz'
    np.savez(raw, initial=states[0].cpu().numpy(), states=states[:, :m].cpu().numpy(),
             cmd=torch.stack(commands).cpu().numpy(), roots=states[1:, :, :10].cpu().numpy(),
             origins=env.origins.cpu().numpy(), qerr=qerr.cpu().numpy())
    return items, digest(raw)


def report(tag, n, items, scores):
    brief = {k: {f: v for f, v in item.items() if f not in ('durations', 'outcomes', 'movie')}
             for k, item in items.items()}
    labels = dict(old='原组', new='新增', blind='原留出', test='新留出')
    text = '　'.join(f'{labels[g]} {scores[g]:.2%}' for g in GROUPS)
    arm = ARMS.get(tag, '')
    bank44.event('check', 'U43' if tag == 'U43' else '复验_'+tag, text, stage='final',
                 method=arm[:1], size=arm[1:] or 'S', n=n, step=0 if tag == 'U43' else 36,
                 rounds=36, items=brief, **scores)


def run(out, protocol):
    import torch
    from eval44 import groups, library
    from src.parallel_h1 import ParallelH1
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    info = checkpoint_info(protocol)
    bank, meta = library('U44pilot', True, 'cuda:0', out)
    check_meta(meta)
    max_angle = float(bank.data[:, [33, 46]].abs().rad2deg().amax())
    require(max_angle <= 1., 'Unexpected guard activation')
    keep = protocol['clips']
    plan = dict(protocol, items={}, training=info, names={k: meta[k]['name'] for k in keep},
                max_twist_deg=max_angle)

    class Recorded(ParallelH1):
        capture = None

        def state(self):
            state = super().state()
            if self.capture is not None:
                self.capture.append(state.clone())
            return state

    env = Recorded(len(meta)*REPETITIONS)
    require(env.substeps == 4 and abs(env.dt*120-1) < 1.e-7, 'Unexpected physics clock')
    baseline = None
    for tag, record in plan['files'].items():
        dest = out/tag
        dest.mkdir()
        actor = model_for(tag, record, env.device)
        items, raw = evaluate_one(env, actor, bank, meta, keep, dest)
        if baseline is None:
            baseline = items
        scores = groups(items, baseline)
        save(dest/'summary.json', dict(raw=raw, model=record['sha256'], scores=scores, items=items))
        plan['items'][tag] = {k: items[k]['movie'] for k in keep}
        report(tag, env.count, items, scores)
    require(protocol == inputs(), 'Acceptance inputs changed')
    save(out/'plan.json', plan)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check-only', action='store_true', help='Validate on CPU without creating files')
    args = cli.parse_args()
    protocol = inputs()
    if args.check_only:
        preflight(protocol)
        return
    configure_dashboard()
    REVIEW.mkdir(exist_ok=False)
    save(REVIEW/'protocol.json', protocol)
    (REVIEW/'pid.txt').write_text(str(os.getpid()), encoding='ascii')
    bank44.event('note', 'review', '五组权重正式复验 · 每组 109 条动作 × 16 个匹配位置')
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(headless=True, device='cuda:0',
                           disable_viewport_updates=True, limit_cpu_threads=2)).app
    status = 1
    try:
        run(REVIEW, protocol)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    raise SystemExit(status)


if __name__ == '__main__':
    main()
