"""CPU-only paired analysis of the original forward U43danceFix Isaac traces."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from src.motion_library import digest, geometry, RIG
from src.spec import convert
from src.u4_ik import fk, rig, tensor


BASE = Path(__file__).resolve().parents[2] / "output/mimicnow_h1/U43danceFix"
OUT = BASE.parent / "U43balance/com"
ARMS = np.r_[11:18, 24:31]
LEGS = np.r_[5:11, 18:24]
M = np.array([rig["bodies"][k]["mass"] for k in fk.names])
C = np.array([rig["bodies"][k]["com"] for k in fk.names])
ALL = np.ones(2, dtype=bool)


def read(name):
    return json.loads(name.read_text(encoding="utf8"))


def default(obj):
    return obj.tolist()


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, default=default, ensure_ascii=False,
                                       allow_nan=False, indent=2), encoding="utf8")


def dynamics(x):
    p, o, vel, omega = (y.numpy() for y in fk(*map(tensor, [
        x[:, :3], x[:, 3:12].reshape(-1, 3, 3), x[:, 12:15], x[:, 15:18],
        x[:, 18:49], x[:, 49:]])))
    d = (o @ C[..., None])[..., 0]
    com = np.average(p + d, weights=M, axis=1)
    v = np.average(vel + np.cross(omega, d), weights=M, axis=1)
    return com, v, com[:, :2] + v[:, :2] * np.sqrt(com[:, 2:3] / 9.81)


def poses_com(poses):
    p = convert(tensor(poses[..., :3])).numpy()
    mat = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix()
    r = convert(tensor(mat.reshape(*poses.shape[:2], 3, 3)), "rotation").numpy()
    return np.average(p + (r @ C[..., None])[..., 0], weights=M, axis=1)


def margin(sole, mask, xy):
    if not mask.any():
        return None
    eq = ConvexHull(sole[mask, :, :2].reshape(-1, 2)).equations
    return -100 * (eq[:, :2] @ xy + eq[:, 2]).max()


def stance(mask):
    return ("-", "L", "R", "B")[int(mask[0]) + 2 * int(mask[1])]


def norm(y):
    return np.linalg.norm(y, axis=-1)


def avg_deg(y):
    return np.degrees(abs(y)).mean(-1)


def extract(path, labels, metrics, ref, planned, poses):
    assert digest(path) == metrics["trace"]
    t = torch.load(path, map_location="cpu", weights_only=True)
    n = len(t["s1"])
    assert n == metrics["steps"] and np.isfinite(t["s1"].numpy()).all()
    a = np.concatenate([t["s"][:1, 0], t["s1"][:, 0]]).astype(float)
    r = Rotation.from_quat(a[:, [4, 5, 6, 3]]).as_matrix()
    x = np.column_stack([a[:, :3], r.reshape(n + 1, 9), a[:, 7:]])
    z = ref[:n + 1]
    com, v, xc = dynamics(x)
    rc, rv, rx = dynamics(z)
    locked = x.copy()
    locked[:, 49 + ARMS] = 0
    arm_v = v - dynamics(locked)[1]
    sole = geometry(x)[2]
    rs = geometry(z)[2]
    raw = t["sole"][:, 0].numpy()
    sole_error = norm(sole[1:] - raw).max()
    sole[1:] = raw
    start = metrics["start"]
    sampled = poses[start:start + n, [labels.index(k) for k in fk.names]]
    com_error = norm(poses_com(sampled) - com[1:]).max()
    assert com_error < 1e-5, com_error
    assert sole_error < 1e-5, sole_error
    xy = norm(x[:, :2] - z[:, :2])
    assert abs(xy[1:].mean() - metrics["xy_m"]) < 1e-5
    fz = t["contact"][:, 0, :, :, 2].numpy().astype(float)
    residual = M.sum() * (np.diff(v[:, 2]) * 30 + 9.81) - fz.mean(1).sum(1)
    cmd = t["target"][:, 0].numpy() - z[1:, 18:49]
    rows = []
    for i in range(n + 1):
        plan = planned[min(i, len(planned) - 1)]
        row = dict(step=i, seconds=i / 30, planned=stance(plan),
                   ref_sole_min_cm=100 * rs[i, ..., 2].min(-1),
                   sole_min_cm=100 * sole[i, ..., 2].min(-1),
                   com_m=com[i], v_com_mps=v[i], xcom_m=xc[i],
                   ref_com_m=rc[i], ref_v_com_mps=rv[i], ref_xcom_m=rx[i],
                   ref_xcom_planned_margin_cm=margin(rs[i], plan, rx[i]),
                   com_xy_error_cm=100 * norm(com[i, :2] - rc[i, :2]),
                   v_com_xy_error_mps=norm(v[i, :2] - rv[i, :2]),
                   xcom_both_margin_cm=margin(sole[i], ALL, xc[i]),
                   pelvis_m=x[i, :3], pelvis_delta_cm=100 * (x[i, :3] - z[i, :3]),
                   pelvis_xy_error_cm=100 * xy[i],
                   arm_abs_deg_s=avg_deg(x[i, 49 + ARMS]),
                   ref_arm_abs_deg_s=avg_deg(z[i, 49 + ARMS]),
                   arm_error_deg=avg_deg(x[i, 18 + ARMS] - z[i, 18 + ARMS]),
                   arm_v_com_mps=arm_v[i], arm_v_xy_mps=norm(arm_v[i, :2]))
        if i:
            f = fz[i-1].mean(0)
            mask = f > 5
            row.update(fz_N=f, fz_substeps_N=fz[i-1],
                       vertical_momentum_residual_N=residual[i-1],
                       load_BW=f.sum() / (M.sum() * 9.81), support=stance(mask),
                       missed=stance(plan & ~mask),
                       com_margin_cm=margin(sole[i], mask, com[i, :2]),
                       xcom_margin_cm=margin(sole[i], mask, xc[i]),
                       xcom_margin_20N_cm=margin(sole[i], f > 20, xc[i]),
                       xcom_margin_end_cm=margin(sole[i], fz[i-1, -1] > 5, xc[i]),
                       arm_cmd_error_deg=avg_deg(cmd[i-1, ARMS]),
                       leg_cmd_error_deg=avg_deg(cmd[i-1, LEGS]),
                       waist_cmd_error_deg=avg_deg(cmd[i-1, :3]),
                       cmd_minus_ref_deg=np.degrees(cmd[i-1]))
        rows.append(row)
    return (dict(trace=metrics["trace"], steps=n, terminated=metrics["terminated"],
                 passed=metrics["passed"], max_fk_vs_recorded_com_m=com_error,
                 max_fk_vs_recorded_sole_m=sole_error, rows=rows), x[0])


def window(rows, count):
    rows = rows[1:count+1]

    def first(test, repeat=1):
        for i in range(len(rows) - repeat + 1):
            if all(test(r) for r in rows[i:i+repeat]):
                return i + 1
        return None

    def outside(key, repeat=1):
        return first(lambda r: r[key] is not None and r[key] < 0, repeat)

    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return np.mean(vals) if vals else None

    return dict(steps=count, support="".join(r["support"] for r in rows),
                planned="".join(r["planned"] for r in rows),
                vertical_residual_max_N=max(abs(r["vertical_momentum_residual_N"]) for r in rows),
                vertical_residual_above_1N_steps=[r["step"] for r in rows
                    if abs(r["vertical_momentum_residual_N"]) > 1],
                first_missed_L_2=first(lambda r: r["missed"] in ("L", "B"), 2),
                first_missed_R_2=first(lambda r: r["missed"] in ("R", "B"), 2),
                first_xcom_out=outside("xcom_margin_cm"),
                first_xcom_out_3=outside("xcom_margin_cm", 3),
                first_20N_out_3=outside("xcom_margin_20N_cm", 3),
                first_end_out_3=outside("xcom_margin_end_cm", 3),
                first_both_out_3=outside("xcom_both_margin_cm", 3),
                first_static_out_3=outside("com_margin_cm", 3),
                first_ref_xcom_out_3=outside("ref_xcom_planned_margin_cm", 3),
                first_pelvis_5cm=first(lambda r: r["pelvis_xy_error_cm"] > 5),
                first_com_5cm=first(lambda r: r["com_xy_error_cm"] > 5),
                first_v_error_03=first(lambda r: r["v_com_xy_error_mps"] > .3),
                first_arm_50=first(lambda r: r["arm_abs_deg_s"] > 50),
                no_load_steps=sum(r["support"] == "-" for r in rows),
                xcom_out_steps=sum(r["xcom_margin_cm"] is not None and
                                   r["xcom_margin_cm"] < 0 for r in rows),
                means={k: mean(k) for k in ["xcom_margin_cm", "com_xy_error_cm",
                       "v_com_xy_error_mps", "pelvis_xy_error_cm", "arm_abs_deg_s",
                       "ref_arm_abs_deg_s", "arm_v_xy_mps", "arm_cmd_error_deg",
                       "leg_cmd_error_deg", "waist_cmd_error_deg"]})


def notes(results):
    clips = results["clips"]
    variants = ["U3", "U43"]
    lines = [
        "# 修复版四段舞蹈的动态平衡复核",
        "",
        "仅使用 U43danceFix 正序 main 的原始 Isaac 轨迹。两份策略同曲的复位状态相同。"
        "四段中 U4.3 的重心速度误差均在前 8 步增大，而手臂平均角速度仅 D03 更快。"
        "D01–03 先出现左脚提前卸载。D04 的右脚单支撑符合计划，仍出现前向速度偏差。",
        "",
        "## 全部实测步中的首次事件",
        "",
        "步号从 1 开始，每步 1/30 秒。越界取连续 3 步负裕量的第一步。"
        "双脚列为宽松复核，始终包含未受力脚。位置误差按水平面逐步计算。"
        "横线表示该条轨迹截断前未观察到事件。",
        "",
        "|片段|策略|总步数|受力脚 XCoM 越界|双脚 XCoM 越界|COM 误差 >5 cm|骨盆误差 >5 cm|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, info in clips.items():
        for variant in variants:
            w = info[variant]["full"]
            fields = [w[k] for k in ["steps", "first_xcom_out_3", "first_both_out_3",
                                      "first_com_5cm", "first_pelvis_5cm"]]
            lines.append(f'|{key} {info["name"]}|{variant}|' +
                         "|".join(str(i or "—") for i in fields) + "|")
    lines.extend([
        "",
        "D02 的 U3 完成 120 步动作和 60 步保持，关节跟踪未达标。其他七条均因骨盆高度低于 0.70 m 提前终止。"
        "四段依次取双方都有实测的前 29、34、27、28 步比较，避免用长轨迹尾部稀释平均误差。",
        "",
        "## 早期承重与速度",
        "",
        "首步力按左、右顺序。前 8 步统计双侧 14 臂轴绝对角速度均值、臂关节对全身 COM 水平速度直接贡献的模长均值、"
        "全身 COM 水平速度误差模长均值。最后两列在共同窗口内计算。",
        "",
        "|片段|策略|首步力 N|前 8 步支撑|臂速 °/s|臂贡献 cm/s|速度误差 cm/s|共同 COM 误差 cm|共同骨盆误差 cm|",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for key, info in clips.items():
        for variant in variants:
            r = read(OUT / f"{key}_{variant}.json")["rows"]
            first = info[variant]["first8"]
            m = first["means"]
            common = info[variant]["common"]["means"]
            l, right = r[1]["fz_N"]
            lines.append(f'|{key}|{variant}|{l:.1f}, {right:.1f}|{first["support"]}|'
                         f'{m["arm_abs_deg_s"]:.1f}|{100*m["arm_v_xy_mps"]:.2f}|'
                         f'{100*m["v_com_xy_error_mps"]:.1f}|{common["com_xy_error_cm"]:.2f}|'
                         f'{common["pelvis_xy_error_cm"]:.2f}|')
    lines.extend([
        "",
        "D01 前十步计划双脚，U4.3 前八步仅右脚达到承重阈值。D03 前六步计划双脚，U4.3 第四步已转右。"
        "D04 第 2–10 步计划右脚，U3 第 3 步便恢复双脚，U4.3 维持右脚。"
        "四段首步 U4.3 左踝俯仰指令较 U3 低约 5.0–6.5°，第八步 COM 前向速度相对参考均偏正。"
        "这组同时变化可用来设计干预，单靠轨迹不能判定具体关节的因果作用。",
        "",
        "## D02 极乐净土的分叉",
        "",
        "两者前 34 步均计划双脚。第一个 120 Hz 子步已经出现相反的左右承重偏好，"
        "U3 约 309、42 N，U4.3 约 58、355 N。U4.3 第 2–8 步左脚完全卸载，"
        "第 7 步即使计入左脚投影也已越界，第 9 步重新着地后仍向前偏，"
        "第 16 步起仅左脚达到承重阈值。此处最先出现的差异早于 U4.3 臂速在第 14 步首次超过 50°/s。",
        "",
        "|步|策略|左、右 N|COM 前、左 cm/s|受力脚裕量 cm|双脚裕量 cm|骨盆误差 cm|臂速 °/s|",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    d2 = {k: read(OUT / f"D02_{k}.json")["rows"] for k in variants}
    for i in [1, 2, 7, 9, 11, 14, 16, 34]:
        for k, data in d2.items():
            r = data[i]
            l, right = r["fz_N"]
            a, b = np.array(r["v_com_mps"][:2]) * 100
            lines.append(f'|{i}|{k}|{l:.1f}, {right:.1f}|{a:.1f}, {b:.1f}|'
                         f'{r["xcom_margin_cm"]:.2f}|{r["xcom_both_margin_cm"]:.2f}|'
                         f'{r["pelvis_xy_error_cm"]:.2f}|{r["arm_abs_deg_s"]:.1f}|')
    lines.extend([
        "",
        "## 口径和复核",
        "",
        "- 从项目根目录运行 `python -B experiments/mimicnow_h1/balance43_com.py`。"
        "summary.json 含输入哈希、质量、轴序、窗口汇总。Dxx_U3.json 和 Dxx_U43.json 含逐步明细。"
        "第 0 步是复位，第 i 步用原始 s1[i−1] 对参考 x[i]。计划取 manifest.planned_stance，保持段沿用最后一帧。"
        "位姿与速度采用 H1 世界轴，X 向前、Y 向左、Z 向上。",
        "- 35 个刚体共 50.64 kg，按实际各自质量对 p + R·c 和 v + ω × (R·c) 加权平均。"
        "各步 FK 与另存 PhysX 链接位姿的全身 COM 差小于 0.001 mm。"
        "手臂直接贡献用同一瞬间姿态和其余速度固定，仅将臂轴速度归零再相减。"
        "不包含手臂通过躯干、地面反力引起的间接动力学效应。",
        "- B 表示双脚，L 左，R 右，- 无受力。每脚四子步平均竖直力严格大于 5 N 计入承重。"
        "改用 20 N 或仅末子步 5 N，八条轨迹的首次连续越界步号均不变。"
        "用总质量 × (30 × 相邻步 COM 竖直速度增量 + 9.81) 减双足平均竖直力复核。"
        "共同窗口的残差绝对值均低于 0.009 N。仅 D03 U3 第 42 步超 1 N，约 84.15 N，"
        "该步双足力未解释全部竖直动量变化，原因未定。",
        "- XCoM = COMxy + Vxy × √(COMz / 9.81)。裕量取点到支撑凸包各边内向法线的最小有符号距离，正值在内。"
        "按步末每只受力脚完整四角投影，可能高估脚尖或足缘的实际支撑。无承重脚时记 null。"
        "四子步平均力和步末几何时间点略有不同。此近似忽略高度变化、角动量、换脚和未来落点，"
        "不能把负裕量当作跌倒的充分判据。D03 参考自身第 7 步也出现连续负裕量。"
        "每曲每版仅一条正序轨迹，无法推断成功概率。",
    ])
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = BASE / "inputs/manifest.json"
    clips = read(manifest)
    reports, records = {}, {}
    for variant in ("U3", "U43"):
        d = BASE / variant / "main"
        r = read(d / "result.json")
        assert r["manifest"] == digest(manifest) and r["mode"] == "main"
        assert r["sha256"] == digest(Path(r["checkpoint"]))
        assert r["poses"] == digest(d / "actual.npz")
        assert (r["physics_hz"], r["control_hz"]) == (120, 30)
        reports[variant] = r
        with np.load(d / "actual.npz") as raw:
            records[variant] = raw["poses"], raw["names"].tolist()
    results = dict(manifest=digest(manifest), rig=digest(RIG), mass_kg=M.sum(),
                   links=fk.names, masses_kg=M, axes=[j["name"] for j in rig["joints"]],
                   checkpoints={v: r["sha256"] for v, r in reports.items()}, clips={})
    for key, meta in clips.items():
        ref_file = BASE / "inputs" / (key + ".npz")
        assert meta["hash"] == digest(ref_file)
        ref = np.load(ref_file)["x"].astype(float)
        planned = np.asarray(meta["planned_stance"], dtype=bool)
        assert len(planned) >= 121
        traces, resets = {}, {}
        for variant, report in reports.items():
            poses, labels = records[variant]
            metrics = report["metrics"][key]
            assert metrics["ref_hash"] == meta["hash"]
            trace = BASE / variant / "main" / (key + ".pt")
            traces[variant], resets[variant] = extract(trace, labels, metrics, ref,
                                                       planned, poses)
        delta = abs(resets["U3"] - resets["U43"]).max()
        assert delta < 1e-5, delta
        common = min(t["steps"] for t in traces.values())
        info = dict(name=meta["name"], ref_hash=meta["hash"], max_reset_delta=delta)
        for variant, data in traces.items():
            write(f"{key}_{variant}.json", data)
            rows = data.pop("rows")
            info[variant] = dict(**data, first8=window(rows, 8), common=window(rows, common),
                                 full=window(rows, data["steps"]))
            print(key, variant, "common", common, "support/plan",
                  info[variant]["common"]["support"], info[variant]["common"]["planned"],
                  "x-out3/both3/ref3/pelvis5/arm50",
                  [info[variant]["full"][k] for k in ["first_xcom_out_3", "first_both_out_3",
                  "first_ref_xcom_out_3", "first_pelvis_5cm", "first_arm_50"]],
                  "force1", np.round(rows[1]["fz_N"]), "8-step arm avg",
                  round(info[variant]["first8"]["means"]["arm_abs_deg_s"], 1))
        results["clips"][key] = info
    write("summary.json", results)
    notes(results)


if __name__ == "__main__":
    main()
