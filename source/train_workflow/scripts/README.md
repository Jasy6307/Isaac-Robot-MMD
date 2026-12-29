# G1 命令行工具

本目录仅放可执行工具。G1 测试已迁入 [../tests/](../tests/README.md)，日常通过根目录 `run_tests.py` 运行。

| 工作 | 推荐入口 |
| --- | --- |
| 已保存遥测的跳跃/转向离线诊断 | `g1_diagnostics.py jump decompose/phases/reference-change/compare/summary`、`turn analyze/compare` |
| 修复脚底 IK、固定根避碰平滑、硬验收 | `g1_ground_motion.py prepare/solve/finalize-ik/smooth/audit` |
| 从 VMD 生成并验收 G1 训练参考 H5 | `sim_main.py --mode g1-prepare-motion` |
| 旧 Cartesian 避碰/平滑复现 | `g1_ground_motion.py legacy-refine --method fidelity/smooth` |
| 可见网格 FCL 复查 | `audit_full_meshes.py --pair-scope hands/all` |
| 认可动作回归 | `regress_ground_motion.py` |
| 原三步工作流和 VMD 流水线 | 上级 `g1_vmd_0_replay.py`、`g1_vmd_1_train.py`、`g1_vmd_2_eval.py`、`g1_vmd_pipeline.py` |

保留的旧命令兼容入口：

- `audit_hand_meshes.py` → 同一网格检查实现，默认 `hands`，保持旧手部碰撞对和 head 包含检查范围。VMD 流水线现已显式调用 `audit_full_meshes.py --pair-scope hands`。
- `refine_collision_fidelity.py`、`smooth_collision_segment.py` → `utils/grounding/legacy_refinement.py` 的两个数值参数模式，保持原参数、文件输出、续算与窗口选项。实际优化算法不再复制两份。

旧优化模式保留历史的仅脚底下界约束，不能冒称已包含新版源支撑/腾空和左右脚高度上下界验收。新修复 IK 工作使用 `g1_ground_motion.py smooth`，范围见 [正式链路说明](../utils/grounding/README.md)。

第三轮将 `smooth_h5_full_legs.py`、`smooth_h5_leg_window.py`、`repair_h5_leg_spikes.py` 收敛为 `utils/motion/legacy_leg_full.py`、`legacy_leg_local.py`，旧入口均保留；也可用 `g1_ground_motion.py legacy-legs full/window/spikes`。三种优化策略、预算、采样位置及硬验收分别保留，共享 H5 读取、脚底指标和保护其他通道的导出。它们继续属于历史方法，不代表新版固定根 grounding 验收。

七个旧诊断入口保留参数及可导入函数，业务实现收敛为 `utils/jump_reports.py`、`jump_comparison.py`、`turn_analysis.py`。原 `analyze_jump_diagnostics.py` 和 `analyze_auto_jump.py` 已是薄入口，不重复计数。

`decompose_jump_tracking.py`、`mark_jump_phases.py`、`analyze_turn.py` 默认将新报告另存 `output/g1_diagnostics/<任务>/<时间戳>/`，可用 `--output-dir` 指定目录。已有 JSON/图片拒绝覆盖；显式指定原遥测目录仍可生成尚不存在的报告。其他显式输出路径也拒绝覆盖已有报告。跳跃分解/阶段工具保持 stdout JSON，输出目录提示写入 stderr。转向比较可用 `--control-diagnostics`、`--treatment-diagnostics` 指向单独保存的分析目录。

全段旧平滑拒绝隐式覆盖已有 solver state/report；显式 `--resume_npz` 仍支持原续算/`--export_state` 语义。成品 H5、媒体和历史输出不做搬移。第三轮整理前源码与 SHA-256 清单见 [压缩快照](../../archive/script_round3_20261117/README.md)。

## 生成 G1 训练参考 H5

在项目的 `isaac61` PowerShell 中运行。

```powershell
python sim_main.py --mode g1-prepare-motion --vmd "media\dance\IRIS_OUT\IRIS_OUT.vmd" --no-video
```

默认从第 0 帧处理前 90 秒，源动作更短时用实际长度。`--seconds` 可指定时长。输出默认另存到 `output/dance_auto` 下的带时间戳目录，或通过 `--output-dir` 指定新目录。

### 动态平衡与单脚支撑

默认 `--balance auto` 在避碰及手臂稳定完成后，对实际成品运行质心修正和单脚支撑优化。每首舞从本次源足高和帧率自动识别左右支撑，排除双脚支撑、接触未知、腾空及起落保护段。连续单脚支撑且压力中心持续越界至少 0.30 秒时，生成左右镜像、按区间长度平滑过渡的腰部偏航、侧倾和俯仰候选。第二步保持骨盆、双腿、颈部和手臂关节通道不变。默认 `--balance-workers 5` 用于并行求解质心修正窗口。

离线估计分两次求解。先仅允许支撑脚受力，计算半体重以下的支撑缺口和力矩残差。再假设摆动脚也可触地，估计恢复平衡会借用多少摆动脚支撑。保留降低借力和压力中心误差、且不增加支撑缺口及合力与力矩综合误差的候选。重新编码后按整段及窗口接缝检查，局部回退新增超标或身体包络冲突。估计值不代表实际接触时间。

查看 `result.json` 的 `balance.applied` 和 `balance.reason`。只有通过动力学、接触、几何、完整网格和手臂复核的结果才会替换本次输出中的训练参考。候选未达标时保留原有已通过常规验收的 H5，`training_h5_ready` 仅描述最终交付文件。研究候选保存在 `balance/balance_candidate.h5`，不得据此认定单脚支撑已解决。每个窗口的两侧、试算、选择和回退记录见 `balance/balance.json` 的 `single_support.windows`。全网格报告见 `reports/balance_mesh.json`。

有匹配的检查点时可显式加 `--balance-checkpoint <路径> --balance-seeds 42 43 44`，并配置 Isaac Sim 许可。该选项额外启动无窗口 PLAY，逐个种子配对回放原动作和候选至末帧保持结束，按 120 Hz 地面接触力分别检查各单脚支撑区间。5 N 判定接触，另统计支撑脚独立承重至少半个体重的采样数。提前结束、任一区间退化或没有摆动脚接触减少时不通过。报告见 `reports/balance_replay.json`。不提供检查点时不会自动寻找其他舞蹈的策略，也不启动训练。

`--balance off` 跳过平衡阶段。`--balance audit` 在贴地 IK 和最终平滑后仅出报告。`--balance repair` 在固定根轨迹前修正，最终检查遇到超限或接触状态不明时停止发布。这两种显式检查模式不接收检查点。

已有 G1 或带颈部的 G1+ 参考可单独运行以下工具。输入必须来自同一次重定向，帧数、起点、采样率和机器人型号须对应。省略 `--repair` 只检测，`--interval 330 421` 限制试修到与这个左闭右开帧区间相交的完整窗口。

```powershell
python -m source.train_workflow.scripts.g1_balance --input "fixed_ik.h5" --targets "grounding/targets.npz" --robot "assets/g1_29dof_o6_hand_V3.usd" --output-dir "output/balance_review" --repair
```

检查以源足高低于 1 cm 作为支撑证据，双脚均高于 2.5 cm 作为腾空证据，其余单列。每只支撑脚取距最低碰撞点 3 mm 内的球心投影。默认摩擦系数 0.65，可通过 `--friction` 调整。压力中心超出 15 mm、合力残差超过体重的 5%、力矩残差除以体重超过 15 mm 或腿腰力矩超出 USD 驱动上限均标记。使用 67 ms 高斯滤波和采样差分，结果用于筛查，冲击、转轴接触和电机实际力矩需要独立验证。

仅在已知支撑下压力中心连续越界至少 0.30 秒时启动局部修正。逐帧超标记录和正式验收门槛保持不变。报告中的 `sustained_frames` 统计任意动态指标连续超标达到该时长的帧数。

每段源腾空前 0.4 秒至落地后 0.3 秒保留完整姿态，并复核离地、落地两侧的全身线动量和绕质心的角动量。修正后的根水平位移、脚底碰撞球水平位移、关节角度变化分别限制在 3 cm、1 cm、5° 以内。报告按支撑与腾空分别统计超标帧。`failed_inside_protected_stencil` 表示完整差分和滤波邻域都在保护区内的超标帧，调整保护区外的动作无法消除这些告警。接触未知的帧仍阻止发布。

可用 `python -m source.train_workflow.scripts.balance_replay_guard --report balance.json --baseline old_rollout.h5 --trial new_rollout.h5 --output output/replay_review` 生成回退试验。两个回放均需覆盖全部参考帧，使用相同检查点和重置种子。工具检查每个修正窗口到下一次修正前的倾角、根水平跟踪和髋部误差，仅在三项同时变差时提议回退。窗口之间会相互影响，试验版必须从头复验，包含末帧保持，不能自动替换原参考。

对已有避碰结果的 G1 O6 或对应带颈 G1+，可在上面的独立修正命令末尾增加 `--body-proxy assets/g1_29dof_o6_hand_V3.usd --device cuda:0`。检查器在身体包络或脚底约束冲突处恢复原姿态，向两侧平滑过渡，再检查有无新增动态超标。原动作自身有冲突时可能无法恢复。身体包络不覆盖新增头颈，必须用实际目标机器人复核。

`balance.json` 记录分窗选择、失败区间和几何检查，`before.npz`、`after.npz` 保存逐帧指标。单独运行产生的 `balance_candidate.h5` 仅供复核，仍需按候选根轨迹重做避碰平滑、全网格和最终动力学验收。

原始 VMD 入口沿用 G1 O6 模型。已有带颈 G1+ 成品使用上述独立命令，指定对应的 `--robot assets/g1_plus_o6/g1_plus_o6_dance.usda`、同一次生成的源足高和身体代理。独立命令也支持配对回放，报告在 `replay/reports/balance_replay.json`，仅作检查，不发布训练参考或替代头颈网格验收。

验收后的训练输入是 `deliverables/arm_stabilized.h5`。把 `result.json` 中的 `training_h5` 路径传给 `python sim_main.py --mode g1-train` 的 `--motion_h5`。同时指定 `--dance IRIS_OUT` 时，舞蹈名用于归档训练日志，参考轨迹取显式指定的 H5。

默认还会生成三列复核录像。需要录像时去掉 `--no-video`，并用 `--accept-eula` 确认 Isaac Sim 许可，或沿用已配置的 `OMNI_KIT_ACCEPT_EULA=YES`。`--audio` 可指定音乐，默认查找同目录同名音频，无匹配时录制静音视频。

- 从原始 VMD 烘焙爱音动作。源足 IK/FK 由足 IK 关键帧数量选择，IK 模式尊重源开关。`--leg-mode` 可显式选择。G1 使用当前 O6 USD、同侧腿蒙皮鞋底、骨盆坐标变换和贴地 IK。确定支撑时的鞋底范围为 −0.3 至 3 mm，真正腾空按源动作复核。
- 左列从当前贴地 IK 计算避碰基线，中列在同一基线上做源手腕和掌心引导的双臂平滑，右列用爱音 PMX 原动作及 PhysX 次级物理。爱音从中性姿态预热再进入首帧，正式缓存恢复原 VMD 时间码。录制沿用共享的角色外观、地面和相机。
- `--retries` 默认 3。碰撞复查发现漏检配对时加可见网格凸包约束，难解区间用固定序列的姿态偏置重算。双臂阶段会根据原动作的速度与高频信号识别异常，在局部改用渐入渐出的高斯初值，按抽搐评分与碰撞距离筛选，再用原约束重解。重试与筛选均由代码完成。
- 验收检查关节角度、速度、mimic、根通道、接触/腾空、双臂超阈值帧、逐帧和四分之一帧处的 0.5 mm 所选包络间距、FCL 可见网格及训练 H5 读取格式。该 G1 资产已知的机械 CAD 接触会记录。检查范围是离散运动学采样。
- `result.json` 分别记录 `training_h5_ready` 和 `video_state`。动作验收通过后先发布 H5，再录制视频。录像失败以非零状态退出并报告原因，已发布的 H5 仍可传给训练入口。动作验收失败时，`reports/` 保留各次检查、选用初值和违规片段，`logs/` 保存进程日志。
