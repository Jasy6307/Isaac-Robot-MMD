"""CPU audit of fixed-dance observations. Never runs Kit, training or a simulated rollout."""
import json
from pathlib import Path

import numpy as np
import torch

from src.motion_library import digest
from src.pace43 import retime
from src.robot import load
from src.symmetry import Mirror
from src.u3 import U3
from src.u41 import IDX, NA, obs
from src.u42 import U42
from src.u43 import U43, prepare

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / 'output/mimicnow_h1'
DANCE = ROOT / 'U43danceFix'
TWIST = [15, 28]
WRIST = [16, 17, 29, 30]
ARMS = [11, 12, 13, 14, 24, 25, 26, 27]
NECK = [3, 4]
UPPER = sorted(NECK + ARMS + TWIST + WRIST)
JOINTS = load()['joints']
LIMITS = torch.tensor([j['limits'] for j in JOINTS])


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def bank(folder, expected_hash, count):
    path = ROOT / folder / 'manifest.json'
    assert digest(path) == expected_hash
    manifest = read(path)
    assert len(manifest) == count
    motions = {}
    for key, meta in manifest.items():
        file = path.parent / (key + '.npz')
        assert digest(file) == meta.get('ref_hash', meta.get('hash'))
        with np.load(file) as data:
            x = data['x']
        assert x.shape == (meta.get('steps', 120) + 61, 80) and np.isfinite(x).all()
        motions[key] = x
    return motions


def distribution(rows):
    """Angle ranges in degrees. Velocity ranges in degrees/s, speed norms in rad/s."""
    def stats(v):
        return dict(zip(('min', 'median', 'p95', 'max'), np.percentile(v, [0, 50, 95, 100]).tolist()))

    def axes(offset):
        return {JOINTS[i]['name']: stats(np.degrees(rows[:, offset+i])) for i in TWIST+WRIST}

    return dict(frames=len(rows), twist_wrist_deg=axes(18), twist_wrist_deg_s=axes(49),
                root_tilt_deg=stats(np.degrees(np.arccos(rows[:, 11].clip(-1, 1)))),
                upper_rate_norm_rad_s=stats(np.linalg.norm(rows[:, 49+np.array(UPPER)], axis=1)),
                waist_leg_rate_norm_rad_s=stats(np.linalg.norm(rows[:, 49+np.array(IDX)], axis=1)))


def datasets(freeze, dance_hash):
    train = bank('U43dev', freeze['manifest'], 54)
    train.update(bank('U43extra', freeze['extra'], 21))
    novel = bank('U43blind', freeze['blind_sha256'], 16)
    dance = bank('U43danceFix/inputs', dance_hash, 4)
    recipe = read(ROOT / 'U43e2/training.json')
    assert recipe['keys'] == list(train) and recipe['args']['pace']
    assert recipe['pace_sha256'] == digest(Path(__file__).parent / 'src/pace43.py')
    mirror = Mirror(load())
    # Exactly the reference bank of train43.py:113-118, including velocity-limited retiming.
    rates = (.7, .84, .94, 1.06)
    originals = list(train.values())
    paced = originals + [retime(x, rate) for rate in rates for x in originals]
    augmented = paced + [mirror('reference', torch.tensor(x)).numpy() for x in paced]
    assert len(augmented) == 750
    summary = {}
    for name, clips in [('base75', originals), ('augmented750', augmented),
                        ('unseen16', list(novel.values())), ('dance4', list(dance.values()))]:
        summary[name] = dict(clips=len(clips), all_rows=distribution(np.concatenate(clips)),
                             active_targets=distribution(np.concatenate([x[1:-60] for x in clips])))
    summary['unseen16_by_id'] = {k: distribution(x) for k, x in novel.items()}
    summary['dance_by_id'] = {k: distribution(x[1:-60]) for k, x in dance.items()}
    train_rows = np.concatenate(augmented)
    dance_rows = np.concatenate([x[1:-60] for x in dance.values()])
    outside = {}
    for j in TWIST+WRIST:
        q = np.degrees(train_rows[:, 18+j])
        t = np.degrees(dance_rows[:, 18+j])
        outside[JOINTS[j]['name']] = int(((t < q.min()-.1) | (t > q.max()+.1)).sum())
    summary['dance_active_outside_augmented_q_range_by_more_than_0.1deg'] = outside
    mean = torch.tensor(np.concatenate([x[1:-60] for x in originals])[:, 18:49].mean(0))
    symmetric_mean = .5 * (mean + mirror('action', mean[None])[0])
    return summary, dance, symmetric_mean


def replay(dance, freeze, dance_hash):
    """Rebuild targets from the measured pre-step states, without using post-step states."""
    traces, checks = {}, {}
    for v, cls, filename in [('U3', U3, 'U3.pt'), ('U42', U42, 'U4.2.pt'), ('U43', U43, 'U4.3.pt')]:
        path = DANCE / v / 'main'
        result = read(path / 'result.json')
        cp = ROOT / v / filename
        assert digest(cp) == result['sha256'] and result['manifest'] == dance_hash
        assert result['version'] == v and result['mode'] == 'main'
        if v != 'U3':
            assert digest(cp) == freeze['sha256' if v == 'U43' else 'seed_actor_sha256']
        model = cls(cp, 'cpu')
        traces[v], checks[v] = {}, dict(sha256=digest(cp), clips={})
        for k, x in dance.items():
            file = path / (k + '.pt')
            metric = result['metrics'][k]
            assert digest(file) == metric['trace'] and metric['ref_hash'] == digest(DANCE / 'inputs' / (k+'.npz'))
            raw = torch.load(file, map_location='cpu', weights_only=True)
            d = {key: raw[key][:, 0] for key in ('s', 's1', 'target', 'pd_ratio')}
            ref, frame = torch.from_numpy(x), torch.zeros(1, dtype=torch.long)
            act = model.bind(ref, frame)
            commands = []
            for i, s in enumerate(d['s']):
                frame[0] = i
                commands.append(act(s[None], ref[i+1:i+2]))
            clamped = torch.cat(commands).clamp(LIMITS[:, 0], LIMITS[:, 1])
            diff = (clamped - d['target']).abs().max().item()
            assert diff < 1.e-5 and len(commands) == metric['steps']
            traces[v][k] = d
            checks[v]['clips'][k] = dict(steps=len(commands), max_abs_target_delta_rad=diff,
                                        mobile=bool(getattr(model, 'mix', True)), flip=bool(getattr(model, 'flip', False)))
    return traces, checks, model.actor


def common_prefix(traces, dance):
    lengths = {k: min(120, *(len(t[k]['s']) for t in traces.values())) for k in dance}
    ref = torch.cat([torch.from_numpy(dance[k][1:n+1, 18:49]) for k, n in lengths.items()])
    report = dict(steps=lengths, total=len(ref))
    for v, clips in traces.items():
        q = torch.cat([clips[k]['s1'][:n, 13:44] for k, n in lengths.items()])
        pd = torch.cat([clips[k]['pd_ratio'][:n] for k, n in lengths.items()])
        report[v] = {}
        for label, ids in [('upper', UPPER), ('waist_legs', IDX)]:
            report[v][label] = dict(measured_mae_deg=(q-ref)[:, ids].abs().rad2deg().mean().item(),
                                    abs_pd_ratio_ge_0_999_fraction=(pd[..., ids].abs() >= .999).float().mean().item())
    return report


def sensitivity(actor, dance, traces, mean):
    """One-step counterfactuals. Keep previous residuals, preview, geometric features and PD lead fixed."""
    assert NA == 15 and actor.index.tolist() == IDX
    features, prevs, next_rows, targets = [], [], [], []
    spans = {}
    for k, x in dance.items():
        row = torch.from_numpy(prepare(x)[0])
        s = traces[k]['s']
        begin = len(features)
        prev = torch.zeros(1, NA)
        for i, state in enumerate(s):
            current = obs(state[None], row[i:i+1], prev)
            features.append(current)
            prevs.append(prev)
            _, prev = actor.command(actor(current), prev, row[i+1:i+2])
        spans[k] = slice(begin, len(features))
        next_rows.append(row[1:len(s)+1])
        targets.append(traces[k]['target'])
    x, prev, nxt = map(torch.cat, (features, prevs, next_rows))
    assert torch.equal(x[:, 90:121], torch.from_numpy(np.concatenate(
        [dance[k][:len(traces[k]['s']), 18:49] for k in dance])))

    def command(a):
        cmd, _ = actor.command(actor(a), prev, nxt)
        return cmd.clamp(LIMITS[:, 0], LIMITS[:, 1])

    reference = command(x)
    baseline_error = (reference - torch.cat(targets)).abs().max().item()
    assert baseline_error < 1.e-5
    report = dict(measured_steps=len(x), batch_replay_max_delta_rad=baseline_error, masks={})
    norms = actor.net[0].weight.norm(dim=0)
    report['first_layer_column_l2'] = dict(twist_q=norms[[105, 118]].tolist(),
        twist_qd=norms[[136, 149]].tolist(), q_median=norms[90:121].median().item(),
        qd_median=norms[121:152].median().item())
    report['symmetric_base_mean_rad'] = mean.tolist()

    def stats(delta):
        return dict(mean_abs_deg=delta.abs().mean().item(), max_abs_deg=delta.abs().max().item(),
                    first_step_ankle_pitch_delta_deg=delta[0, [IDX.index(9), IDX.index(22)]].tolist())

    for name, ids in [('twist', TWIST), ('wrist', WRIST), ('distal', TWIST+WRIST),
                      ('shoulder_elbow', ARMS), ('neck', NECK), ('upper', UPPER)]:
        for mode in ('q', 'qd', 'q_qd', 'errors', 'q_qd_errors', 'mean_q_zero_qd'):
            y = x.clone()
            cols = []
            if mode in ('q', 'q_qd', 'q_qd_errors', 'mean_q_zero_qd'):
                cols += [90+i for i in ids]
            if mode in ('qd', 'q_qd', 'q_qd_errors', 'mean_q_zero_qd'):
                cols += [121+i for i in ids]
            if mode in ('errors', 'q_qd_errors'):
                cols += [start+i for start in (13, 44) for i in ids]
            y[:, cols] = 0
            if mode == 'mean_q_zero_qd':
                y[:, [90+i for i in ids]] = mean[ids]
            cmd = command(y)
            assert torch.equal(cmd[:, UPPER], reference[:, UPPER])
            delta = (cmd - reference)[:, IDX].rad2deg()
            report['masks'][name+'_'+mode] = dict(columns=cols, mean_abs_deg=delta.abs().mean().item(),
                max_abs_deg=delta.abs().max().item(), by_clip={k: stats(delta[span]) for k, span in spans.items()})
    return report


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    freeze = read(ROOT / 'U43/freeze.json')
    for file, sha in freeze['inference_files'].items():
        assert digest(REPO / file) == sha
    dance_hash = digest(DANCE / 'inputs/manifest.json')
    summary, dance, mean = datasets(freeze, dance_hash)
    traces, checks, actor = replay(dance, freeze, dance_hash)
    result = dict(script_sha256=digest(Path(__file__)), dance_manifest_sha256=dance_hash,
        method=['CPU only. No parameter update or physics simulation.',
                'all_rows includes initial pose and 60 hold frames. active_targets is x[1:-60].',
                'Augmented bank counts copies equally, not by actual PPO sampling frequency.',
                'Common prefix compares measured post-step angles with the corresponding next reference.',
                'PD ratio is pre-solve demand divided by effort limit. It is not measured torque.',
                'Sensitivity uses all U43 main pre-step states and their unmodified previous residuals.',
                'Mask names indicate zeroed observations except mean_q_zero_qd, using the symmetric base mean.',
                'Report clamped waist/leg target changes. No inference about resulting survival is made.'],
        distribution=summary, replay=checks, common_prefix=common_prefix(traces, dance),
        sensitivity=sensitivity(actor, dance, traces['U43'], mean))
    path = ROOT / 'U43balance/sensitivity.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(path)
    for key in ('twist_q', 'twist_qd', 'twist_q_qd', 'twist_q_qd_errors'):
        r = result['sensitivity']['masks'][key]
        print(key, r['columns'], round(r['mean_abs_deg'], 5), round(r['max_abs_deg'], 5))


if __name__ == '__main__':
    main()
