# 12 · U1 参考条件策略

后续 [首次未见动作测试](13-holdout.md) 通过 7/12。下文的 22/22 仅覆盖拟合使用的开发参考。

2026-12-29。**同一冻结文件在 22 条开发参考上通过 22 项。** [连续播放与选段](../../media/recordings/Anon_H1_U1.html) · [U1.pt](../../output/mimicnow_h1/unified01/U1.pt) · [拟合记录](../../output/mimicnow_h1/unified01/train.json) · [汇总](../../output/mimicnow_h1/unified01/report.json)

| 组别 | 通过 | 帧数 | 实测视频 |
|---|---:|---:|---|
| [基础 L0–L5](../../output/mimicnow_h1/U1_LT/L/result.json) | 6/6 | 1,650 | [L/T 前 55 秒](../../media/recordings/Anon_H1_U1_LT.mp4) |
| [组合 T1–T8](../../output/mimicnow_h1/U1_LT/T/scores.json) | 8/8 | 3,332 | [L/T 第 55 秒起](../../media/recordings/Anon_H1_U1_LT.mp4#t=55) |
| [移动 M1–M8](../../output/mimicnow_h1/U1_M/result.json) | 8/8 | 1,884 | [M 组](../../media/recordings/Anon_H1_U1_M.mp4) |

## 训练方式与适用范围

[拟合入口](unify.py) 以 F1 和八个已验收的 M 组控制器为教师，用最小二乘训练一个条件参数生成器。训练在 CPU 上完成，本次没有重新训练世界模型或做大规模在线强化学习。[控制入口](src/unified.py) 使用同一组固定系数，从整段参考计算 17 个特征，包括水平净位移、位移极值、朝向、左右膝差和速度。推理不传入动作编号，不读取单项权重或教师轨迹。

每个回合开始时，网络生成 32 个控制参数和反馈层权重，计算 F1 输出与移动控制输出的混合比例。**固定的是 U1 的生成器和基座，运行时反馈参数随参考变化。** 本轮 L/T 混合比例均为 0，M 均为 1。M 组特征矩阵秩为 8，足以精确插值这 8 组参数。对照原独立实测，八条新轨迹的关节指令和每步状态均逐元素相同。

全部 22 条参考用于拟合，成绩属于已知动作回归。未验证未见动作、在线流式输入、跨动作无重置衔接或扰动鲁棒性。每次绑定一段参考，不能在同一实例上同时绑定多条不同参考。下一步应使用留出动作和连续切换测试，检查特征变化时的稳定性。

## 复测

SHA256 为 `3d8896e9df28d6d85e328deaaac76b3658dd7254d40fd6eaef5adb0226297286`。三个报告均记录同一哈希。[验收入口](unified_eval.py) 在 Isaac Sim 6.1 中新建场景，使用对称 Anon V4、GPU PhysX、120/30 Hz。L/T 按原三环境流程执行，录像取第一个环境。M 使用独立单环境，沿用原物理评分。每条从起始姿态重新开始。录像使用本轮刚采集的实际连杆位姿。

从仓库根目录的 Isaac 环境运行以下示例，使用未占用的目录和视频文件名。

```powershell
python experiments/mimicnow_h1/unify.py unified_repeat
python experiments/mimicnow_h1/unified_eval.py --checkpoint output/mimicnow_h1/unified_repeat/U1.pt --run repeat_LT
python experiments/mimicnow_h1/unified_eval.py --checkpoint output/mimicnow_h1/unified_repeat/U1.pt --run repeat_M --mobile
python experiments/mimicnow_h1/record_720p.py --run output/mimicnow_h1/repeat_LT --out media/recordings/repeat_LT.mp4
python experiments/mimicnow_h1/record_720p.py --run output/mimicnow_h1/repeat_M --out media/recordings/repeat_M.mp4
```

[本轮汇总脚本](unified_report.py) 固定指向 unified01、U1_LT、U1_M 和对应成片，复跑其他目录需要调整路径。
