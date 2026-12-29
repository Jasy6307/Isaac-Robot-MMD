"""Single-thread CPU evidence on the 40 native H03 frames, excluding all appended rows."""
from prep443 import U, LIB, HERE, Path, digest, read, save, np  # BLAS threads fixed to 1 before NumPy
import warnings
from unittest.mock import patch

import torch
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial.transform import Rotation, Slerp

from cmu4_source import parse
from src import u4_check
from src.u4_ik import fk, geometry, norm, rig, runs, tensor


def one_thread(*args, **kw):
    # scipy passes unknown HiGHS options through to the underlying solver.
    kw.setdefault('options', {}).update(threads=1, parallel=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Unrecognized options detected.*', OptimizeWarning)
        return linprog(*args, **kw)


def source(info, air):
    row = info['row']
    raw = LIB/row['BVH相对路径']
    ref = LIB/row['归一化相对路径']
    assert digest(raw) == row['SHA256'] and digest(ref) == info['input_hash']
    p, h, floor, count = parse(raw.read_bytes())
    with np.load(ref, allow_pickle=False) as f:
        ix = f['source_indices']
        assert np.array_equal(f['p'], p) and np.array_equal(f['heights'], h)
        assert np.array_equal(ix, np.arange(1, count, 4)) and len(ix) == 40
    # Independent of the retargeted foot heights and the smoothed root used in IK.
    speed = norm(np.gradient(p[:, [5, 6, 12, 13], :2], axis=0)*30).min(1)
    az = np.diff(p[:, 0, 2], n=2)*900
    windows = []
    for seg in runs(air):
        windows.append(dict(frames=seg.tolist(), bvh_indices=ix[seg].tolist(),
                            min_marker_height_cm=float(h[seg].min()*100),
                            min_horizontal_speed_mps=float(speed[seg].min()),
                            mean_pelvis_az_mps2=float(az[seg-1].mean())))
    return h, dict(bvh=str(raw), sha256=digest(raw), normalized=digest(ref),
                   floor_m=floor.tolist(), windows=windows, flight_samples=int(air.sum()),
                   source_mean_pelvis_az_mps2=float(az[air[1:-1]].mean()),
                   min_source_marker_height_cm=float(h[air].min()*100),
                   min_marker_speed_mps=float(speed[air].min()),
                   last_marker_heights_cm=(100*h[-1]).tolist(),
                   source_both_above_1cm=np.flatnonzero(h.min(1) > .01).tolist(),
                   pelvis_az_mps2=az.tolist(), heights_cm=(100*h).tolist())


def collisions(x):
    # Additional inter-frame samples use linear translation and joint angle
    # interpolation with SO(3) slerp. The official gate only uses integer frames.
    t = np.arange(40)
    tau = np.arange(157)/4
    rot = Slerp(t, Rotation.from_matrix(x[:, 3:12].reshape(-1, 3, 3)))(tau)
    y = np.column_stack([np.interp(tau, t, col) for col in x.T])
    y[:, 3:12] = rot.as_matrix().reshape(-1, 9)
    y[::4] = x
    p, r, *_ = fk(*(tensor(a) for a in (y[:, :3], y[:, 3:12].reshape(-1, 3, 3),
                                        y[:, 12:15], y[:, 15:18], y[:, 18:49], y[:, 49:])))
    depth, pairs, count = u4_check.collisions(p.numpy(), r.numpy())
    assert count == 87
    def peak(values, frames):
        return dict(mm=float(values.max()), frame=float(frames[values.argmax()]) if values.max() else None,
                    above_1mm=int((values > 1).sum()), samples=len(values))
    result = dict(native=peak(depth[::4], t), quarter=peak(depth, tau),
                  quarter_pairs_mm=pairs, pair_count=count)
    return p.numpy()[::4], r.numpy()[::4], depth[::4], result


def inspect(path, h, air, mass):
    meta = read(path.with_suffix('.json'))
    assert meta['ref_hash'] == digest(path)
    with np.load(path, allow_pickle=False) as f:
        x = f['x'][:40]
        scaled_h = h*meta['qa']['scale']
        np.testing.assert_allclose(scaled_h, f['original_heights'][:40], atol=1.e-7)
        _, _, sole, com = geometry(x)
        foot = sole[..., 2].min(2)
        assert np.array_equal(air, f['flight'][:40]) and np.array_equal(air, foot.min(1) > .01)
        p, r, depth, hits = collisions(x)
        np.testing.assert_allclose(depth, f['collision_mm'][:40], atol=1.e-5)
        with patch.object(u4_check, 'linprog', one_thread):
            ok = u4_check.dynamics(p, r, sole)
        assert np.array_equal(ok, f['id_ok'][:38])
    flight = air[1:-1]
    core = flight & air[:-2] & air[2:]
    support_core = ~(flight | air[:-2] | air[2:])
    assert not ok[flight].any()
    # In free flight the required external force apart from gravity is zero.
    # Test only linear momentum. No inference of sufficient dynamic feasibility.
    force = mass*(np.diff(com, n=2, axis=0)*900 + [0., 0., 9.81])
    def fraction(mask):
        return dict(frames=int(mask.sum()), feasible=int(ok[mask].sum()), ratio=float(ok[mask].mean()),
                    failed=(np.flatnonzero(mask & ~ok)+1).tolist())
    def residual(mask):
        a = force[mask]
        return dict(frames=len(a), within_8N_per_axis=int((np.abs(a).max(1) <= 8).sum()),
                    median_N=float(np.median(norm(a))), max_N=float(norm(a).max()),
                    vertical_rms_mps2=float(np.sqrt(np.mean((a[:, 2]/mass)**2))),
                    frame_indices=(np.flatnonzero(mask)+1).tolist(), required_force_N=a.tolist())
    return dict(path=str(path), sha256=digest(path), collisions=hits,
                source_sole_rms_cm=float(100*np.sqrt(np.mean((foot-scaled_h)**2))),
                last_sole_heights_cm=(foot[-1]*100).tolist(), original_gate=fraction(np.ones_like(ok)),
                support_only=fraction(~flight), support_interior=fraction(support_core),
                flight=residual(flight), flight_interior=residual(core))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    info = read(U/'sources.json')['H03']
    original = Path(info['old'])
    assert info['start'] == 0 and info['steps'] == 39 and digest(original) == info['old_hash']
    with np.load(original, allow_pickle=False) as f:
        air = f['flight'][:40]
    assert not air[0] and not air[-1]
    h, evidence = source(info, air)
    mass = sum(rig['bodies'][k]['mass'] for k in fk.names)
    paths = dict(old=original, r0=U/'r0/H03.npz', r3=U/'r3/H03.npz')
    results = {k: inspect(path, h, air, mass) for k, path in paths.items()}
    save(U/'flight.json', dict(motion='H03', source=evidence, variants=results,
        script=digest(Path(__file__)), gate=digest(HERE/'src/u4_check.py'), mass_kg=mass,
        max_legacy_rate=float((~air[1:-1]).mean()), native_frames=40, control_hz=30,
        definitions=[
            '原生 0–39 帧，1.3 秒。中心差分只看 1–38。排除追加制动和保持。四分之一帧为插值抽检。',
            '原 BVH 的 120 Hz 序列去首个 T 姿后每四帧取样。足高取踝和趾相对各自第 5 百分位的较小值。'
            '源标记、速度和骨盆下加速度支持存在短暂腾空。没有测力板，不能确定每次触地瞬间。',
            '逆动力学沿用 u4_check 约束。无角点低于或等于 1 cm 时直接返回 False，不能据此否定跑步腾空。',
            '支撑另算中心帧有接触的 22 帧。interior 要求前后各一帧同相，避免差分跨越着地冲击。',
            '腾空只查质心平动必要条件。35 个刚体按质量加权，计算 m(a+g)，逐轴容差沿用 8 N。'
            '未检查角动量和关节力矩，差分会放大位置误差，不代表真实受力。',
            '旧版碰撞已改善，但源足高误差、支撑可行性和腾空质心轨迹仍不合格。'
            '建议继续保留作留出诊断，先恢复切段处的落脚并分相调整动力学，再重验。']))
    for k, r in results.items():
        print(k, r['collisions'], r['support_only'], 'air interior', r['flight_interior'])


if __name__ == '__main__':
    main()
