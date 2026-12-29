# 07 · 下肢训练与六项复测

[目录](README.md) · [基础三项](06-stage-c.md) · [训练 Dashboard](../../output/mimicnow_h1/lower_train01/dashboard.html)

2026-12-28 在本机 Isaac Sim 6.1、GPU PhysX、120/30 Hz 下，用对称 Anon V4 完成训练。重新启动仿真后，三个并行环境加载同一份 [L5.pt](../../output/mimicnow_h1/lower_train01/L5.pt)，分段执行六条已见参考，全部通过。检查点 SHA256 为 `e2a977b0fd4ecc287147f16c723cff7707eb7295ddad8e845b73ac46a03b9d0d`。

## 冻结复测

| 动作 | 含收尾时长 | 平均关节误差 | 物理表现 |
|---|---:|---:|---|
| L0 自然站立 | 7 秒 | 0.39° | 通过原站立检查 |
| L1 双臂前举放下 | 8 秒 | 0.46° | 通过原抬手和收尾检查 |
| L2 左右挥手转头 | 10 秒 | 0.49° | 通过原双侧动作检查 |
| L3 下蹲起立 | 8 秒 | 0.54° | 骨盆下降 14.35 cm，屈膝约 62° |
| L4 左右移重 | 10 秒 | 0.43° | 四次移重，承重侧平均载荷占比 87.7%–89.5% |
| L5 原地踏步 | 12 秒 | 0.55° | 右、左、右、左，四次抬脚最高净空分别为 5.58、5.52、5.66、5.61 cm |

每段末帧保持 2 秒。按[下肢验收实现](src/lower_validation.py)，L3 要求下蹲超过 10 cm、屈膝超过 45°。L4 和 L5 检查各次侧移与承重比例。L5 按物理足盒底面四角的最低点判断离地，单步峰值须超过 2.5 cm，至少 4 帧无接触且净空超过 1.5 cm。本次每步均有 8 帧达标，支撑脚保持承重，摆动脚随后落地。全程未观察到双脚同时失去支撑的控制帧。

[独立复测结果](../../output/mimicnow_h1/lower_eval01/result.json) 与[离线复核](../../output/mimicnow_h1/lower_eval01/contact_review.json) 均通过。根据刚体质量与正运动学重算，L4 全身质心横向范围约为 −4.05 至 +4.44 cm。L5 结束时足部最大位移约 1.14 cm。物理足盒的净空与 PMX 鞋面视觉效果需分开评价。

## 训练方法与边界

[策略](src/lower_policy.py) 冻结原 L2 分支，依据参考腿部角度和速度启用新增腿部反馈。先用带反馈的示范数据做岭回归初始化，再在局部世界模型中优化残差与价值网络。示范控制器仅用于采样。六项共用一个检查点，原 L2 分支保留基础动作能力。

[训练流程](src/lower_train.py) 从 L2 加载策略、世界模型和价值网络。每级在累计的下肢数据上重新校准动力学，做 300 次世界模型更新和 60 次策略与价值更新，预测窗口 5 步，策略展开 20 步。每条参考用 3 个带噪环境训练、1 个环境留出，到 L5 共 2700 条训练转移和 900 条留出转移。L5 留出轨迹上 20 步预测平均关节误差 0.052°，恒速预测为 2.85°。

[正式训练记录](../../output/mimicnow_h1/lower_train01/result.json) 从初始化到含回测完成为 111.67 秒，不含 Kit 启动、前期调试及独立复测。留出环境使用相同参考，未验证新动作、连续串联、长距离行走或未见舞蹈。

## 复现

在仓库根目录、已配置的 Isaac Sim 环境中运行。每次仿真使用新目录。只复测交付权重时可跳过第一行。扩展检查点由 [lower_body.py](lower_body.py) 加载。

```powershell
python experiments/mimicnow_h1/lower_body.py --mode train --run lower_retrain
python experiments/mimicnow_h1/lower_body.py --mode eval --checkpoint output/mimicnow_h1/lower_train01/L5.pt --run lower_recheck
Set-Location experiments/mimicnow_h1
python -m tests.check_lower_run ../../output/mimicnow_h1/lower_recheck
```
