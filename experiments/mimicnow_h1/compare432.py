"""CPU-only audit of standard motion trials against the original U43eval data."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from accept432 import CP, ROOT, digest, plan, read, require, verify, write
from src.kinematics import Kinematics
from src.motion_library import geometry
from src.robot import load
from src.spec import convert
from src.u42 import foot_diagnostics
from src.u43 import U43
from src.u432 import U431, U432

ORIGINAL = ROOT / 'U43eval'
RIG = load()
FK = Kinematics(RIG)
LIMITS = torch.tensor([j['limits'] for j in RIG['joints']])
SCALE = torch.tensor([j['effort']/j['kp'] for j in RIG['joints']])
KD_RATIO = torch.tensor([j['kd']/j['effort'] for j in RIG['joints']])
SHAPE = dict(s=(75,), s1=(75,), contact=(4, 2, 3), sole=(2, 4, 3), term=(),
             target=(31,), foot_pair=(4, 3), pd_ratio=(4, 31))


def close(actual, expected, name):
    if type(expected) is float:
        require(actual is not None and abs(actual-expected) < 1e-6, name)
    else:
        require(actual == expected, name)


def poses(path, s, sole):
    with np.load(path) as data:
        names = data['names'].tolist()
        raw = torch.tensor(data['poses'])
    require(raw.shape == (len(s), 35, 7) and len(names) == 35 and set(names) == set(FK.names), path.name)
    pose = raw[:, [names.index(name) for name in FK.names]]
    require(torch.isfinite(pose).all() and (pose[..., 3:].norm(dim=-1)-1).abs().max() < 1e-5, path.name)
    ref = Rotation.from_quat(s[:, [4, 5, 6, 3]].numpy()).as_matrix()
    post = s.double()
    pos, rot, _, _ = FK(post[:, :3], torch.tensor(ref), post[:, 7:10], post[:, 10:13],
                         post[:, 13:44], post[:, 44:75])
    actual = convert(pose[..., 3:], 'quaternion').reshape(-1, 4)[:, [1, 2, 3, 0]]
    matrix = Rotation.from_quat(actual.numpy()).as_matrix().reshape(rot.shape)
    row = np.column_stack([s[:, :3], ref.reshape(len(s), 9), s[:, 7:]])
    deviations = dict(max_link_position_m=(convert(pose[..., :3])-pos).abs().max().item(),
                      max_matrix_element=float(np.abs(matrix-rot.numpy()).max()),
                      max_sole_m=float(np.abs(geometry(row)[2]-sole.numpy()).max()))
    require(max(deviations.values()) < 2e-5, f'{path.name}: {deviations}')
    return deviations, pose


def recompute(tr, x, m, k, video, start, foot_ref):
    """Recompute release conditions solely from post-step state and reference."""
    s = tr['s1'][:, 0].numpy()
    n, active = len(s), m['steps']
    target = x[1:n+1]
    error = np.degrees(np.abs(s[:, 13:44]-target[:, 18:49]))
    xy = np.linalg.norm(s[:, :2]-target[:, :2], axis=1)
    threshold = np.minimum(.70, target[:, 2].astype(float)-.20).astype(np.float32)
    term = s[:, 2] < threshold
    require(np.array_equal(term, tr['term'][:, 0].numpy()) and not term[:-1].any(), k+' terminal flag')
    ended = bool(term[-1])
    require(n == len(x)-1 or ended, k+' truncated without a terminal state')
    speed = None if ended else float(np.linalg.norm(s[-60:, 7:9], axis=1).mean())
    q, drift, p95 = float(error.mean()), float(xy.mean()), float(np.quantile(xy, .95))
    failures = []
    if ended:
        failures.append('termination')
    if q > 10 or xy.mean() > .15 or p95 > .30:
        failures.append('tracking')
    if not ended and (speed > .05 or xy[-1] > .05):
        failures.append('finish')
    tilt = np.degrees(np.arccos(np.clip(1-2*(s[:, 4]**2+s[:, 5]**2), -1, 1)))
    force = tr['contact'][:, 0, :, :, 2].mean(1).numpy()
    speedfoot = np.linalg.norm(np.diff(tr['sole'][:, 0, ..., :2].numpy(), axis=0), axis=-1).mean(-1)*30
    contact = speedfoot[(force[:-1] > 5) & (force[1:] > 5)]
    return dict(**foot_diagnostics(tr, x, foot_ref), label=k, name=m['name'], ref_hash=m['ref_hash'],
                planned=len(x)-1, steps=n, active_steps=active, video_start=start, video=video,
                completed_active=n > active or (n == active and not ended), terminated=ended,
                passed=not failures, fail=failures, q_deg=q, xy_m=drift, p95_m=p95, last_xy_m=float(xy[-1]),
                active_q_deg=float(error[:active].mean()), active_xy_m=float(xy[:active].mean()),
                hold_mps=speed, last_z=float(s[-1, 2]), min_z=float(s[:, 2].min()),
                sub70=int((s[:, 2] < .70).sum()), peak_tilt_deg=float(tilt.max()), last_tilt_deg=float(tilt[-1]),
                no_support=int((force.max(1) < 5).sum()), mobile=True, flip=False,
                contact_speed_mps=float(contact.mean()) if contact.size else None)


def audit_trace(folder, k, row, x, m, video, start, foot_ref, proof=None):
    path, pose_path = folder/(k+'.pt'), folder/(k+'.npz')
    hashes = dict(trace_sha256=digest(path), poses_sha256=digest(pose_path))
    tr = torch.load(path, map_location='cpu', weights_only=True)
    n = len(tr['s1'])
    name = folder.name+'/'+k
    require(0 < n < len(x) and tr.keys() == SHAPE.keys(), name+' trace')
    if proof is not None:
        require(all(proof[t] == value for t, value in hashes.items()), name+' trial hashes')
        require(proof['active'] == [False, False] and proof['bitwise_equal_steps'] == n and
                proof['forwards'] == [n, n] and proof['physics_steps'] == 4*n and
                len(proof['action_sha256']) == 2 and len(set(proof['action_sha256'])) == 1 and
                len(bytes.fromhex(proof['action_sha256'][0])) == 32, name+' dual forward record')
    for field, shape in SHAPE.items():
        require(tr[field].shape == (n, 1)+shape and torch.isfinite(tr[field]).all()
                and tr[field].dtype == (torch.bool if field == 'term' else torch.float32), name+'/'+field)
    require(torch.equal(tr['s'][1:], tr['s1'][:-1]), name+' state continuity')
    initial = tr['s'][0, 0].numpy().copy()
    quat = Rotation.from_matrix(x[0, 3:12].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
    if quat @ initial[3:7] < 0:
        initial[3:7] *= -1
    require(np.max(np.abs(initial-np.r_[x[0, :3], quat, x[0, 12:]])) < 1e-5, name+' reset')
    demand = (tr['target']-tr['s'][..., 13:44])/SCALE-KD_RATIO*tr['s'][..., 44:]
    pd_diff = (demand-tr['pd_ratio'][:, :, 0]).abs().max().item()
    require(pd_diff < 2e-5, name+' PD')
    residuals, pose = poses(pose_path, tr['s1'][:, 0], tr['sole'][:, 0])
    expected = recompute(tr, x, m, k, video, start, foot_ref)
    require(row.keys() == expected.keys(), name+' metric fields')
    for field, value in expected.items():
        close(row[field], value, name+'/'+field)
    return tr, pose, dict(**hashes, **residuals, max_pd_ratio_error=pd_diff)


def replay(models, tr, x, k):
    r, clock = torch.tensor(x), torch.zeros(1, dtype=torch.long)
    policies = {name: model.bind(r.clone(), clock) for name, model in models.items()}
    targets = []
    for t, state in enumerate(tr['s']):
        commands = []
        for name, actor in policies.items():
            cmd = actor(state.clone(), r[t+1:t+2].clone())
            require(name == 'U43' or not actor.active, k+' active branch '+name)
            commands.append(cmd)
        require(all(torch.equal(c.view(torch.int32), commands[0].view(torch.int32)) for c in commands[1:]),
                f'{k} CPU forward mismatch at step {t+1}')
        targets.append((commands[0]/SCALE*SCALE).clamp(LIMITS[:, 0], LIMITS[:, 1]))
        clock.add_(1)
    error = (torch.stack(targets)-tr['target']).abs().max().item()
    require(error < 5e-5, f'{k} target error {error}')
    return error


def summarize(rows, keys):
    data = [rows[k] for k in keys]
    total = lambda name: sum(v[name] for v in data)
    def fraction(a, b):
        return total(a)/total(b) if total(b) else None
    return dict(count=len(data), passed=total('passed'), terminated=total('terminated'),
        completed_active=total('completed_active'), failures=[k for k in keys if not rows[k]['passed']],
        planned_steps=total('planned'), measured_steps=total('steps'),
        measured_active_steps=sum(min(v['active_steps'], v['steps']) for v in data),
        mean_q_deg=total('q_deg')/len(data), mean_xy_m=total('xy_m')/len(data),
        pooled_slip_mps=fraction('slip_sum', 'slip_samples'), support=fraction('loaded_in_stance', 'target_stance_foot_frames'),
        clear_fraction=fraction('actual_clear_in_swing', 'target_clear_foot_frames'), brake_mps=fraction('brake_sum', 'brake_frames'))


@torch.inference_mode()
def audit(folder):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    result = read(folder/'result.json')
    info, motions = plan(result['e05_only'])
    require(info == read(folder/'plan.json') == {k: result[k] for k in info}, 'Run plan mismatch')
    current = result['metrics']
    require(list(current) == list(motions) == list(result['proof']), 'Missing or reordered trials')
    old = read(ORIGINAL/'result.json')['metrics']
    require(digest(ORIGINAL/'result.json') == read(ORIGINAL/'verified.json')['result_sha256'], 'Baseline hash')
    models = {name: cls(CP, 'cpu') for name, cls in [('U43', U43), ('U431', U431), ('U432', U432)]}
    checks = {}
    for tag, keys in info['groups'].items():
        require(read(folder/(tag+'_progress.json')) == {k: current[k] for k in keys}, tag+' saved metrics')
        start = 0
        for k in keys:
            m, x = motions[k]
            foot_ref = geometry(x)[2]
            a, pa, qa = audit_trace(ORIGINAL, k, old[k], x, m, 'Anon_H1_U43_'+tag+'.mp4',
                                     old[k]['video_start'] if result['e05_only'] else start, foot_ref)
            b, pb, qb = audit_trace(folder, k, current[k], x, m, 'Anon_H1_U432_'+tag+'.mp4',
                                     start, foot_ref, result['proof'][k])
            start += len(x)-1
            common = min(len(a['s']), len(b['s']))
            equal = {field: torch.equal(a[field], b[field]) for field in SHAPE}
            qb['max_action_replay_error_rad'] = replay(models, b, x, k)
            if equal['s'] and equal['target']:
                qa['max_action_replay_error_rad'] = qb['max_action_replay_error_rad']
            else:
                qa['max_action_replay_error_rad'] = replay({'U43': models['U43']}, a, x, k)
            paired = {}
            for name, trace in [('U43', a), ('U431_U432', b)]:
                post = trace['s1'][:common, 0].numpy()
                target = x[1:common+1]
                paired[name] = dict(q_deg=float(np.degrees(abs(post[:, 13:44]-target[:, 18:49])).mean()),
                    xy_m=float(np.linalg.norm(post[:, :2]-target[:, :2], axis=1).mean()))
            diff = (a['s1'][:common]-b['s1'][:common]).abs()
            different = (diff != 0).any(-1).flatten().nonzero().flatten()
            checks[k] = dict(U43=qa, U431_U432=qb, matching_tensors=equal, identical_trace=all(equal.values()),
                identical_poses=torch.equal(pa, pb), common_steps=common, common=paired,
                first_different_post_step=int(different[0])+1 if len(different) else None,
                max_pelvis_difference_m=diff[..., :3].max().item(), max_joint_difference_rad=diff[..., 13:44].max().item(),
                before=old[k]['passed'], after=current[k]['passed'])
        print('AUDITED', tag, len(keys), 'same traces', sum(checks[k]['identical_trace'] for k in keys), flush=True)
    verify(info['files'])
    stats = {}
    for tag, keys in dict(**info['groups'], all=list(motions)).items():
        stats[tag] = dict(U43=summarize(old, keys), U431_U432=summarize(current, keys),
            identical_traces=sum(checks[k]['identical_trace'] for k in keys),
            identical_poses=sum(checks[k]['identical_poses'] for k in keys),
            changed_pass=[k for k in keys if old[k]['passed'] != current[k]['passed']],
            equal_forward_steps=sum(result['proof'][k]['bitwise_equal_steps'] for k in keys))
    return dict(device='cpu', script_sha256=digest(Path(__file__)), checkpoint_sha256=digest(CP),
        baseline_sha256=digest(ORIGINAL/'result.json'), result_sha256=digest(folder/'result.json'),
        method='Independent CPU forward checks on saved pre-step state. U431 and U432 shared one verified PhysX trial per clip.',
        max_target_error_rad=max(c[version]['max_action_replay_error_rad'] for c in checks.values() for version in ('U43', 'U431_U432')),
        groups=stats, clips=checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', default='U432std')
    run = parser.parse_args().run
    require(run.isidentifier() and run.startswith('U432'), 'Use an acceptance run folder')
    report = audit(ROOT/run)
    write(ROOT/run/'comparison.json', report)
    print('VERIFIED', run, report['groups']['all'], 'max target error', report['max_target_error_rad'])
