# 06 · 基础动作闭环与复测

[目录](README.md) · [验收协议](05-validation.md) · 2026-12-28

## 交付与范围

六项复测见 [下肢报告](07-lower.md)。本篇基础三项使用 [续训后的 L2.pt](../../output/mimicnow_h1/stage_c_resume02/L2.pt)。完整检查点 SHA256 为 `a68796e90c57068e86ae55ad3ebfecc0058e27b2e80d446f46c4395a52078952`。本机 Isaac Sim 6.1、Isaac Lab、GPU PhysX、120/30 Hz。未启用渲染、动作后处理或在线学习。

| 运行 | 用途 |
|---|---|
| [首轮训练](../../output/mimicnow_h1/stage_c_train01/result.json) · [Dashboard](../../output/mimicnow_h1/stage_c_train01/dashboard.html) | 先 L0 调试，再 L1 正式验收，最后 L2 扩展，每次回测已学动作 |
| [首版独立复测](../../output/mimicnow_h1/stage_c_eval01/result.json) | 首版 L2 通过，但右肩 pitch 在 6.77 秒处峰值偏差 17.67° |
| [L1 检查点](../../output/mimicnow_h1/stage_c_train01/L1.pt) · [续训记录](../../output/mimicnow_h1/stage_c_resume02/result.json) · [Dashboard](../../output/mimicnow_h1/stage_c_resume02/dashboard.html) | 恢复 L1 后用已有训练轨迹修正双臂投影，重练 L2。保留首轮 |
| [最终独立复测](../../output/mimicnow_h1/stage_c_eval02/result.json) · [指标](../../output/mimicnow_h1/stage_c_eval02/validation.json) | 新进程加载同一份冻结权重，不调用示范控制器。每段从第 0 帧开始，含 2 秒末帧保持 |

## 最终独立复测

各项取 3 个并行环境中的最差值。采用相同初姿与确定性策略，未分别随机化种子 42、43、44。三行不计为三种动作或独立泛化样本。

| 动作及原始轨迹 | 步数 | 关节均值 / 峰值 | 骨盆 XY 均值 / P95 | 支撑滑移 | 收尾水平速度 |
|---|---:|---:|---:|---:|---:|
| [L0 自然站立](../../output/mimicnow_h1/stage_c_eval02/policy2_L0.pt) | 210 | 0.386° / 1.25° | 0.71 / 0.85 cm | 0.183 mm/s | 0.040 cm/s |
| [L1 双臂前举放下](../../output/mimicnow_h1/stage_c_eval02/policy2_L1.pt) | 240 | 0.460° / 2.19° | 1.41 / 2.56 cm | 0.176 mm/s | 0.464 cm/s |
| [L2 左右挥手转头](../../output/mimicnow_h1/stage_c_eval02/policy2_L2.pt) | 300 | 0.491° / 8.35° | 1.09 / 1.59 cm | 0.163 mm/s | 0.218 cm/s |

- 三段全程完成，无跌倒、重置或非有限值。两脚接触覆盖均为 100%。本轮低骨盆终止线 0.72 m，脚对地竖直力按四子步平均大于 5 N 算接触，取脚盒后跟和前掌的水平差分速度均值。
- L1 的 3–4 秒保持段，双手相对同侧肩向前至少 39.48 cm，垂直差最大 1.14 cm。要求前伸超过 32 cm、高差小于 8 cm。放下后最后一秒双手平均低于肩部至少 30 cm。
- L2 左右腕关节峰峰值均约 0.66 rad，各有 3 次过零，同侧颈 yaw 平均约 0.50 rad。要求摆幅超过 0.30 rad、至少 3 次过零、同侧转头超过 0.25 rad、手部平均高于肩部 4 cm。实测左右手分别高约 8.06 和 8.44 cm。评估的是腕部摆动，无手指驱动。
- [检查代码](src/c_checks.py) 同时要求关节均值 ≤10°、XY 均值 ≤15 cm、P95 ≤30 cm、支撑滑移 ≤10 cm/s、末帧水平速度 ≤5 cm/s、双脚接触覆盖 ≥98%。

## 实际学习流程

1. [程序化参考与示范](src/c_reference.py) 在双脚支撑范围内提供稳定的局部样本。各动作采集 4 行独立控制噪声轨迹，其中 3 行用于训练、1 行留出。累计训练 2250 条转移，留出 750 条。同一动作的噪声版本不代表新动作。
2. [世界模型](src/c_models.py) 使用当前状态和关节目标误差，拟合线性局部动力学及神经网络残差。每级按累计数据重新校准，5 步连续窗口训练 240 次，批量 256。留出轨迹从真值起点连续预测 1、5、20 步，中途不注入真值。最终 20 步关节均值误差 L0/L1/L2 分别为 0.038°、0.065°、0.077°，恒速外推分别为 1.63°、2.14°、4.63°。根位置误差分别约 1.25、1.89、2.30 mm。
3. 策略由监督拟合的参考投影与可训练反馈网络构成。投影输入含下一帧参考角度、速度、肩部非线性特征和当前骨盆前向位置、速度。续训加入双臂实测跟踪误差回归。投影在推演时冻结，反馈网络通过可微世界模型更新。每级 60 次更新，每次从 128 个连续窗口起点展开 20 步，价值网络拟合跟踪代价的 λ 回报。代价含姿态、关节速度、骨盆位置、朝向与偏离初始化的惩罚。
4. [课程入口](src/curriculum.py) 每级保存网络、参考训练样本、留出样本、配置、随机数状态和接口哈希。支持级间续训，重建优化器，不支持任意更新步的精确续跑。验收只加载策略，由网络产生目标角，按 H1 尺度转为控制量。无根节点纠偏写入、锁脚或额外控制器。
5. 首轮计时约 86 秒，续训约 48 秒，计时从课程初始化到本次进程内验收完成，均不含 Kit 启动、前期调试与额外独立复测。只适用于此次小规模双脚支撑试验。

这是带示范初始化的局部世界模型训练。未实现全量 MimicNow 采样与优化组件，尚未验证单脚接触切换、未见动作、长舞蹈或泛化。数值复测不包含 PMX 视觉检查。

## 复现

在项目根目录和现有 isaac61 环境执行。运行名须唯一，每行完成后再运行下一行。监控页在各输出目录的 dashboard.html。每轮应检查 result.json、日志 H1_C_FINISH 和各动作 passed。只加载可信的本地检查点。

```powershell
python experiments/mimicnow_h1/stage_c.py --mode train --run h1_c_first
python experiments/mimicnow_h1/stage_c.py --mode train --checkpoint output/mimicnow_h1/h1_c_first/L1.pt --refine-arms --run h1_c_refine
python experiments/mimicnow_h1/stage_c.py --mode eval --checkpoint output/mimicnow_h1/h1_c_refine/L2.pt --run h1_c_final_eval
```

只复测已交付权重时，最后一行换用 `output/mimicnow_h1/stage_c_resume02/L2.pt`。
