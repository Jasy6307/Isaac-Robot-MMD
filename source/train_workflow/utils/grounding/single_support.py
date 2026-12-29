"""Joint swing-clearance and load retention for a prepared dance reference.

The fitted forces are inverse-dynamics estimates. In particular a second,
counterfactual solve permits a touchdown to estimate reliance on the swing
foot. Neither solve is a policy rollout.
"""
from dataclasses import replace, fields

import numpy as np

from .balance import jump_protection, segments, persistent_mask


def support_windows(desired, fps):
    """Return half-open (start, stop, stance side) spans, excluding jump guards."""
    flight = (desired > .025).all(axis=1)
    free = ~jump_protection(flight, fps)
    stance = desired < .01
    spans = []
    for side in (0, 1):
        single = free & stance[:, side] & ~stance[:, 1-side]
        for start, end in segments(persistent_mask(single, fps)):
            spans.append((int(start), int(end), side))
    return sorted(spans)


def profiles(count, side):
    """Two smooth phases. Reflect yaw/roll about the sagittal plane."""
    t = np.arange(count)/(count-1)

    def ramp(x):
        u = x.clip(0, 1)
        return u**3*(10-15*u+6*u*u)

    sign = np.array([1, 1, 1]) if side == 1 else np.array([-1, -1, 1])
    for fade in (.31, .48):
        envelope = ramp(t/.24)*ramp((1-t)/fade)
        blend = ramp((t-.24)/.45)
        for head, tail in (((0, 3.5, 0), (-1, 3.5, -2)),
                           ((0, 3.5, 0), (-2, 3, -1)),
                           ((-2, 3, 1), (-2, 3, 0)),
                           ((-3, 3, 2), (0, 3, 0)),
                           ((0, 2, 0), (0, 2, 0))):
            for direction in (1, -1):
                angles = (1-blend[:, None])*head + blend[:, None]*tail
                yield np.deg2rad(angles*sign*direction*envelope[:, None])


def _slice(m, span):
    return replace(m, delta=m.delta[span], root_pos=m.root_pos[span], root_rot=m.root_rot[span])


def _loads(model, state, span, side):
    # Use the actual single-foot mask for torque/force feasibility. For the
    # diagnostic solve alone, allow the airborne foot to assist at ground level.
    state = replace(state, **{f.name: getattr(state, f.name)[span] for f in fields(state)})
    normal = np.empty((len(state.active), 2))
    errors = model.loads(state, normal_loads=normal)
    relaxed = state.active.copy()
    relaxed[:, (1-side)*4:(2-side)*4] = True
    shared = np.empty_like(normal)
    model.loads(replace(state, active=relaxed), normal_loads=shared)
    return dict(swing_assist_bw=float(shared[:, 1-side].mean()),
                support_deficit_bw=float(np.maximum(.5-normal[:, side], 0).mean()),
                wrench_mse=float(np.mean(errors[:, 0]**2 + errors[:, 1]**2 +
                                         np.maximum(errors[:, 2]-1, 0)**2)),
                peak_motor_ratio=float(errors[:, 2].max()))


def improves(before, after):
    return (after['swing_assist_bw'] < before['swing_assist_bw'] - 1e-6 and
            after['support_deficit_bw'] <= before['support_deficit_bw'] + 1e-7 and
            after['wrench_mse'] <= before['wrench_mse'] + 1e-7 and
            after['peak_motor_ratio'] <= max(1., before['peak_motor_ratio']) + 1e-7)


def refine(checker, base, directory, interval=None, check_body=None):
    """Only edit waist channels. Keep both world foot trajectories exactly fixed."""
    model, fps = checker.dynamics, base.fps
    cols = [base.names.index('waist_'+k+'_joint') for k in ('yaw', 'roll', 'pitch')]
    limits = {j.name: j for j in model.motors}
    motors = [limits[base.names[i]] for i in cols]
    bound = np.deg2rad(5)
    delta = base.delta.copy()
    report = []
    pad = int(.067*fps*4+.5)+3
    spans = support_windows(checker.desired, fps)
    for start, end, side in spans:
        if interval is not None and (end <= interval[0] or start >= interval[1]):
            continue
        lo, hi = max(0, start-pad), min(len(delta), end+pad)
        region = slice(lo, hi)
        core = slice(start-lo, end-lo)
        current = _slice(replace(base, delta=delta), region)
        stance = checker.stance[region]
        initial = model.evaluate(current, stance)
        gap = np.linalg.norm(initial.miss[core], axis=1)
        if not persistent_mask(gap > .015, fps).any():
            continue
        old = _loads(model, initial, core, side)
        row = dict(start=start, end=end, support=('left', 'right')[side],
                   before=old, selected=None, trials=[])
        report.append(row)
        original = checker.motion.q[start:end, cols]
        best = np.mean(gap**2)
        proposals = []
        for index, shift in enumerate(profiles(end-start, side)):
            candidate = current.delta.copy()
            candidate[core, cols] += shift
            trial = replace(current, delta=candidate)
            q = trial.q[:, cols]
            if (np.max(abs(q[core]-original)) > bound+1e-7 or
                    np.any(q[core] < np.array([j.lower for j in motors])-1e-7) or
                    np.any(q[core] > np.array([j.upper for j in motors])+1e-7) or
                    np.any(abs(np.diff(q, axis=0))*fps > np.array([j.velocity for j in motors])+1e-5)):
                continue
            state = model.evaluate(trial, stance)
            loss = float(np.mean(np.sum(state.miss[core]**2, axis=1)))
            if loss < best:
                proposals.append((loss, index, trial, state))
        # Bound expensive contact QPs. The unchanged waist is always available.
        for loss, index, trial, state in sorted(proposals)[:4]:
            metrics = _loads(model, state, core, side)
            row['trials'].append(dict(profile=index, pressure_mse=loss, **metrics))
            if improves(old, metrics):
                row['selected'] = index
                delta[start:end, cols] = trial.delta[core, cols]
                break

    if not any(row['selected'] is not None for row in report):
        return base, report
    candidate = checker.encode(directory/'single_support.h5', delta, base.root_pos, base.root_rot)
    # Neighboring windows share derivative stencils. Recheck the encoded result
    # with full context and revert any coupled regression, including new flags.
    initial = model.evaluate(base, checker.stance)
    was_bad = checker.failures(initial, model.loads(initial))
    while True:
        conflicts = check_body(candidate) if check_body else np.empty(0, dtype=int)
        state = model.evaluate(candidate, checker.stance)
        added = checker.failures(state, model.loads(state)) & ~was_bad
        changed = False
        for row in report:
            if row['selected'] is None:
                continue
            a, b = row['start'], row['end']
            if np.any((conflicts >= a-1) & (conflicts <= b)):
                delta[a:b] = base.delta[a:b]
                row.update(selected=None, rollback='body_proxy')
                changed = True
                continue
            s = slice(a, b)
            side = int(row['support'] == 'right')
            before = _loads(model, initial, s, side)
            after = _loads(model, state, s, side)
            row.update(before=before, after=after)
            if (added[max(0, a-pad):b+pad].any() or not improves(before, after) or
                    np.sum(state.miss[s]**2) >= np.sum(initial.miss[s]**2)):
                delta[s] = base.delta[s]
                row.update(selected=None, rollback='full_context')
                changed = True
        if not changed:
            if added.any() or len(conflicts):
                raise RuntimeError('Unexpected dynamics or geometry changes outside support edits')
            return candidate, report
        remaining = sum(row['selected'] is not None for row in report)
        if not remaining:
            return base, report
        candidate = checker.encode(directory/f'support_{remaining}.h5', delta, base.root_pos, base.root_rot)
