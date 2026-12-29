# 09 · D1 动作库与 D2 首批移动测试

[目录](README.md) · [F1 基线](08-fusion.md) · [双栏播放页](../../media/recordings/Anon_H1_M1_M8_compare.html) · [F1 实测](../../media/recordings/Anon_H1_M1_M8_F1.mp4) · [仅运动学目标](../../media/recordings/Anon_H1_M1_M8_targets.mp4)

2026-12-28。D1 已实现统一存储、质量检查和读取。D2 已建立第一批 8 条移动参考并完成冻结测试，**F1 通过 0/8**。本次建立了能力基线，阶段 D 的多段共享目标仍未达成。没有训练、改权重、调整反馈增益或改变物理频率。

下一步见 [D2.0 并行训练与性能验收](10-parallel.md)。该阶段沿用此处的动作库和冻结 F1，单脚持续支撑留给 D2.1。

## D1 数据

[动作清单](../../output/mimicnow_h1/stage_d_m01/library/library.json) · [状态](../../output/mimicnow_h1/stage_d_m01/library/states.npy) · [接触](../../output/mimicnow_h1/stage_d_m01/library/contacts.npy) · [读取与质检](src/motion_library.py) · [移动参考生成](src/mobility.py)

- 使用对称 Anon V4、31 轴、Z 向上、X 向前、Y 向左。状态为 6888 × 80 的 float32 数组，接触为 6888 × 2 的布尔数组，先左后右。每帧依次存骨盆位置 3、旋转矩阵 9（按行展开）、世界线速度 3、世界角速度 3、关节角 31、关节速度 31。单位为米、弧度、秒。
- 22 条程序化参考包括 14 条原 L/T 回归项与 8 条 M 开发项。旧输入保持原值。镜像、同源变速和重复版本共享来源家族，不计为 22 个独立训练源。未引入外部舞蹈。开发项已公开测试，不进入盲测集。
- 所有条目使用 30 Hz，每条第 0 帧用于初始化，已含 60 步末帧保持。每条记录起始帧、长度、角色规格、源文件与哈希、难度、动作组、事件、质量检查数据。文件级哈希、频率、形状、角色签名及连续边界在加载时检查。训练或评估取 `MotionLibrary.get(key)`，切片用 `window(key,start,steps)`，返回包含起点的 steps + 1 帧，禁止跨片段取样。
- 标签由正运动学推算，物理脚盒最低角点离地 ≤2 mm 记为接触。实测用四个物理子步平均竖直力 >5 N 判定。旧参考存在近似误差，T2 脚盒最低约 −1.26 mm，沿用旧输入便于比较。
- M 组先指定足部落点、支撑和摆动时序、骨盆轨迹，再按实际髋膝踝轴与偏移求双腿逆解。正运动学复核各帧脚踝位置误差低于 0.001 mm，关节速度峰值不超过限值的 38.5%，双脚平面包络无重叠。M8 最小间距仅约 2.15 mm。这里检查了足盒、姿态、速度、片段边界和接触，没有做全身网格自碰撞认证或力矩可行性证明。

## D2 冻结测试

[运行入口](stage_d.py) · [判定逻辑](src/mobility_checks.py) · [逐项数据](../../output/mimicnow_h1/stage_d_m01/result.json) · [指令与质心检查](../../output/mimicnow_h1/stage_d_m01/audit.json) · [对照复跑](../../output/mimicnow_h1/stage_d_m01/control.json)

使用原 [F1.pt](../../output/mimicnow_h1/fusion_v1/F1.pt)，SHA256 为 `e33b97b05ca08f01ba5ce84dedd88171738242100f2b638c35b3f5de170a7ecc`。Isaac Sim 6.1、GPU PhysX，120 Hz 物理、30 Hz 控制。沿用 6 步横向预读和 0.78 增益。每项单环境从第 0 帧开始跑一次，段内无重置。统一以骨盆低于 0.70 m 或非有限状态作为提前终止条件。各项均触发低骨盆终止，误差仅覆盖实测前缀。

| 动作与实测录像 | 目标 | 执行帧 / 计划帧 | 终止时间 | 首次摆动窗口整脚峰值净空 |
|---|---|---:|---:|---:|
| [M1](../../media/recordings/Anon_H1_M1_M8_F1/M1.mp4) | 左脚支撑，右脚离地保持 2 秒 | 83 / 240 | 2.77 s | 5.75 cm |
| [M2](../../media/recordings/Anon_H1_M1_M8_F1/M2.mp4) | 交替抬膝 4 次，目标足高 18 cm | 86 / 372 | 2.87 s | 17.42 cm |
| [M3](../../media/recordings/Anon_H1_M1_M8_F1/M3.mp4) | 右脚向前 20 cm | 87 / 174 | 2.90 s | 5.92 cm |
| [M4](../../media/recordings/Anon_H1_M1_M8_F1/M4.mp4) | 右脚向后 20 cm | 92 / 174 | 3.07 s | 3.16 cm |
| [M5](../../media/recordings/Anon_H1_M1_M8_F1/M5.mp4) | 左脚向左 12 cm | 89 / 174 | 2.97 s | 4.23 cm |
| [M6](../../media/recordings/Anon_H1_M1_M8_F1/M6.mp4) | 右脚向右 12 cm | 93 / 174 | 3.10 s | 4.29 cm |
| [M7](../../media/recordings/Anon_H1_M1_M8_F1/M7.mp4) | 连续前进四步，末步并齐，总位移 54 cm | 87 / 336 | 2.90 s | 5.80 cm |
| [M8](../../media/recordings/Anon_H1_M1_M8_F1/M8.mp4) | 两脚依次换向，骨盆左转 45° | 86 / 240 | 2.87 s | 5.07 cm |

判定同时检查全程、姿态、水平跟踪、支撑、落脚、最终朝向与收尾。关节平均误差 ≤10°，水平平均误差 ≤15 cm、P95 ≤30 cm，支撑滑移 ≤10 cm/s，结束水平位置与两脚落点各偏差 ≤5 cm，结束骨盆与足朝向偏差 ≤10°，收尾双脚接触且平均水平速度 ≤5 cm/s。每次摆动要求峰值净空 >2.5 cm，至少连续 4 帧整脚离地 >1.5 cm 且支撑脚承重，落地后复核双脚接触和落点。M1 连续净空至少 60 帧，M2 各次净空 ≥12 cm 且膝角 ≥55°。完整检查以代码为准。

## 失败定位

1. M1 在摆动窗口连续 29 帧（0.97 秒）满足离地条件。2 秒时目标骨盆向左 7.72 cm，实测向右 1.41 cm。M2 第一次抬脚接近目标高度，但没完成交替。M7、M8 已在第一步失稳，无法据此评估后续三步或完整转身能力。
2. 按实测首次整脚净空 >1.5 cm 的帧比较，全身质心横向投影相对支撑脚盒内侧边缘的余量，目标约 3.43–3.51 cm，实际约 −0.07 至 1.06 cm。负值表示投影在该边缘外。横向余量只描述几何关系，不能单独证明失衡原因。
3. 通过同一读取入口，L5 仍完成 360 帧并通过原验收。新进程复跑 M1、M7 的状态序列与首测逐项相等。八项实测的关节目标按原限位重算，最大绝对差低于 10⁻⁵ rad。控制指令与冻结 F1 一致。
4. 后续优先检查 M1 的移重、支撑踝力矩和摆动腿落点，分离参考可行性与策略误差。保留本轮冻结基线，M 组不得以原地踏步成功替代移动验收。

## 录像与复现

[实际执行校验](../../output/mimicnow_h1/stage_d_m01/F1_verified.json) · [参考动作校验](../../output/mimicnow_h1/stage_d_m01/targets_verified.json)

实际视频 703 帧，23.43 秒，终止处直接切换下一项。另录 1884 帧、62.80 秒的完整目标视频，仅用正运动学驱动，独立标注。两份均为 1280×720、30 fps、正面和侧前方，分别取景。播放页在实测结束后暂停右栏，未添加虚构轨迹。

在仓库根目录使用现有 Isaac 环境，选择未用过的运行名和视频路径。使用旧 F1 目录下的 L/T 参考构建库。重新运行时核对脚本和清单哈希。

```powershell
python experiments/mimicnow_h1/stage_d.py --mode build --run stage_d_repeat
python experiments/mimicnow_h1/stage_d.py --mode eval --run stage_d_repeat
python experiments/mimicnow_h1/record_720p.py --run output/mimicnow_h1/stage_d_repeat --out media/recordings/M_repeat.mp4
python experiments/mimicnow_h1/prepare_mobility_reference.py --run output/mimicnow_h1/stage_d_repeat
python experiments/mimicnow_h1/record_720p.py --run output/mimicnow_h1/stage_d_repeat --out media/recordings/M_repeat_targets.mp4 --reference
```
