"""Development-only landing diagnostics. Run after u42_eval.py, no Kit required."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2] / 'output/mimicnow_h1'
KEYS = ('D01', 'D05', 'D06')
SIDES = ('left', 'right')


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def runs(mask):
    """Inclusive frame numbers, first post-step sample is 1."""
    edge = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip((np.flatnonzero(edge == 1) + 1).tolist(), np.flatnonzero(edge == -1).tolist()))


def slip(sole, force=None, first=1):
    """Horizontal corner speed at two consecutive close-contact samples."""
    near = sole[..., 2] < .01
    if force is not None:
        near &= force[..., None] > 5
    hit = near[1:] & near[:-1]
    speed = np.linalg.norm(np.diff(sole[..., :2], axis=0), axis=-1) * 30
    values = speed[hit]
    if not len(values):
        return dict(samples=0, mean_mps=None, p95_mps=None, peak_mps=None, peak_from=None)
    k = np.unravel_index(np.argmax(np.where(hit, speed, -1)), speed.shape)[0]
    return dict(samples=len(values), mean_mps=float(values.mean()), p95_mps=float(np.quantile(values, .95)),
                peak_mps=float(values.max()), peak_from=first + int(k))


def bow(ref, actual, force):
    z = ref[..., 2].min(-1)
    h = actual[..., 2].min(-1)
    n = len(h)
    swing = z[:n, 0] > .03
    loaded = force[:, 1] > 5
    right = actual[:, 1, :, :2].mean(1)
    return dict(left_target_peak_m=float(z[:, 0].max()), left_target_peak_frame=int(z[:, 0].argmax()+1),
                left_target_peak_observed_m=float(z[:n, 0].max()), left_actual_peak_m=float(h[:, 0].max()),
                left_actual_peak_frame=int(h[:, 0].argmax()+1), left_target_swing_frames=int((z[:, 0] > .03).sum()),
                left_swing_observed=int(swing.sum()),
                left_clear_in_swing=int((swing & (h[:, 0] > .015) & (force[:, 0] < 5)).sum()),
                right_loaded_frames=int(loaded.sum()), right_loaded_in_swing=int((loaded & swing).sum()),
                right_unloaded_ranges=runs(~loaded), right_max_height_m=float(h[:, 1].max()),
                right_center_drift_from_frame1_m=float(np.linalg.norm(right-right[0], axis=-1).max()),
                right_loaded_slip=slip(actual[:, 1], force[:, 1]))


def landings(ref, actual, force, samples):
    n = len(actual)
    planned = ref[..., 2].min(-1) <= .002
    measured = (force > 5) & (actual[..., 2].min(-1) < .01)
    def peak(s, k, j):
        return float(np.linalg.norm(s[k, j, :, :2] - s[k-1, j, :, :2], axis=-1).max()*30)
    events = []
    for side in (0, 1):
        for start, end in runs(~planned[:, side]):
            if end == len(ref) or start == 1:
                continue
            t = end + 1
            event = dict(foot=SIDES[side], target_frame=t, target_transition_peak_mps=peak(ref, t-1, side),
                         actual_at_target_peak_mps=peak(actual, t-1, side) if t <= n else None,
                         target_both_feet_peak_mps=peak(ref, t-1, slice(None)),
                         actual_both_feet_at_target_peak_mps=peak(actual, t-1, slice(None)) if t <= n else None)
            # Match a force-confirmed landing after an actual release during this swing.
            touch = [a for a, _ in runs(measured[:, side])
                     if a > start and abs(a-t) <= 6
                     and any(v < a and v-max(start, u) >= 1 for u, v in runs(force[:, side] <= 5))]
            event['observed_search_end'] = min(n, t+6)
            event['actual_frame'] = None
            if touch:
                a = min(touch, key=lambda x: abs(x-t))
                j = a-1
                end_sample = min(n, j+4)
                near = actual[j, side, :, 2] < .01
                v = np.linalg.norm(actual[j, side, :, :2]-actual[j-1, side, :, :2], axis=-1)*30
                event.update(actual_frame=a, delay_frames=a-t, arrival_peak_near_corner_mps=float(v[near].max()),
                             first_four_samples_peak_vertical_N=float(samples[j:end_sample, :, side].max()),
                             settled_slip=slip(actual[j:end_sample, side], force[j:end_sample, side], a))
            events.append(event)
    return dict(target_close_slip=slip(ref[:n]), actual_close_slip=slip(actual),
                actual_loaded_slip=slip(actual, force),
                matched=sum(e['actual_frame'] is not None for e in events),
                landings=sorted(events, key=lambda e: e['target_frame']))


def transfer(ref, actual, force):
    windows = []
    z = ref[..., 2].min(-1)
    for side in (0, 1):
        swing = 1-side
        for a, b in runs((z[:, side] < .005) & (z[:, swing] > .03)):
            sl = slice(a-1, b)
            f = force[sl]
            h = actual[sl, swing, :, 2].min(-1)
            dominant = (f[:, side] > 5) & (f[:, side] > f[:, swing])
            windows.append(dict(target_support=SIDES[side], start=a, end=b, measured_frames=len(f),
                                loaded_frames=int((f[:, side] > 5).sum()), dominant_frames=int(dominant.sum()),
                                unloaded_swing_clear_frames=int(((h > .015) & (f[:, swing] < 5)).sum()),
                                support_impulse_share=float(f[:, side].sum()/f.sum()) if f.sum() > 0 else None))
    return dict(windows=sorted(windows, key=lambda w: w['start']))


def analyze(folder, refs, progress):
    report = dict(
        note='仅开发集辅助诊断，正式通过条件不变。帧号从重置后第 1 帧起，区间含两端。仅统计实际运行到的动作段，排除末帧保持。',
        force='竖直力为每帧 4 个物理子步均值，负重 >5 N。落脚冲击峰值另用落地起最多 4 帧内各子步。',
        swing='目标摆动脚底高于 3 cm。实测离地要求高于 1.5 cm 且竖直力低于 5 N。D06 支撑侧目标低于 5 mm，主承重要求负重且力大于对侧。',
        slip='同一角点连续两帧低于 1 cm 的水平速度，loaded 与 settled 还要求两帧足部负重。D05 换脚速度单列落脚侧及双脚全部角点，包含非接触点。',
        landing='参考足底回到 2 mm 内。实测匹配前后 6 帧内最近的负重近地起点，要求摆腿期间至少连续两帧卸载。未匹配记 null。落脚后滑速取最多 3 个相邻区间。',
        clips={})
    for key in KEYS:
        file = refs/(key+'.npz')
        trace = folder/(key+'.pt')
        ref = np.load(file)['sole'][1:]
        tr = torch.load(trace, weights_only=True, map_location='cpu')
        observed = len(tr['sole'])
        n = min(len(ref), observed)
        terminated = bool(tr['term'].any())
        if n == 0 or observed > len(ref)+60:
            raise ValueError(f'{key} unexpected trace length {observed}')
        info = dict(name=read(refs/(key+'.json'))['name'], planned_active=len(ref), observed_active=n,
                    trace_steps=observed, terminated=terminated, ref_sha256=digest(file), trace_sha256=digest(trace))
        if progress is not None:
            meta = progress[key]
            if (meta['ref_hash'], meta['active_steps'], meta['steps'], meta['terminated']) != (
                    info['ref_sha256'], len(ref), observed, terminated):
                raise ValueError(f'{key} trace/reference mismatch')
            info['passed'] = meta['passed']
        actual = tr['sole'][:n, 0].numpy()
        samples = tr['contact'][:n, 0, :, :, 2].numpy()
        if (actual.shape != (n, 2, 4, 3) or samples.shape != (n, 4, 2)
                or not all(np.isfinite(v).all() for v in (samples, actual, ref))):
            raise ValueError(f'{key} malformed trace')
        force = samples.mean(1)
        if key == 'D01':
            info.update(bow(ref, actual, force))
        elif key == 'D05':
            info.update(landings(ref, actual, force, samples))
        else:
            info.update(transfer(ref, actual, force))
        report['clips'][key] = info
    return report


if __name__ == '__main__':
    folder = ROOT/'U42eval'
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    report = analyze(folder, ROOT/'U42smooth', read(folder/'dev_progress.json'))
    path = folder/'landing.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(path)
