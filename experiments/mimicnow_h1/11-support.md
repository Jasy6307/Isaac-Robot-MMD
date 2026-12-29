# 11 · D2 持续支撑与移动训练

本页记录各动作独立训练阶段。后续结果见 [U1 同一冻结文件复测 22 项](12-unified.md)。

**2026-12-29 夜训完成。D2.1–D2.5 单项验收 8/8 通过。** [连续播放八段实测](../../media/recordings/Anon_H1_D2_20261229.html)。共 1,884 帧、62.8 秒。已复核全部视频帧数和候选权重哈希。各项使用独立参数，尚未验证统一策略。

[目录](README.md) · [默认配置](10-parallel.md) · [原始验收门槛](09-stage-d.md) · [D2.1 看板](../../output/mimicnow_h1/d21_a/dashboard.html)

北京时间 2026-12-29。**D2.1 M1 已通过数值与录像验收。** 原 F1 在第 83/240 帧终止，连续净空仅 29 帧。新候选完整执行 240 帧，左脚持续承重、右脚整脚净空超过 1.5 cm 连续 82 帧。D2.2 已启动。后续进度见页末。

[720P 实测](../../media/recordings/Anon_H1_night_c_M1_eval_v2.mp4) · [四帧复核](../../output/mimicnow_h1/night_c_M1_eval/frames.jpg) · [结果](../../output/mimicnow_h1/night_c_M1_eval/result.json) · [实测轨迹](../../output/mimicnow_h1/night_c_M1_eval/M1.pt) · [M1 控制参数与反馈权重](../../output/mimicnow_h1/night_c_M1_eval/M1_support.pt)

第三轮 18 代，独立验收采用第 2 代索引 1 的候选。右足最高净空 6.46 cm，着地误差 1.47 cm，结束时左右脚各偏 0.008、3.51 cm。水平跟踪平均误差 1.43 cm，平均关节误差 0.71°，支撑滑移 0.38 cm/s，无双脚失去支撑的帧，末 60 帧平均水平速度 0.45 cm/s。M1 通过仅说明该参考的单环境复测达标，仍需多动作共享与抗扰复测。

按实测 s1 的骨盆、关节角和各连杆质量重建全身质心，向左为正。第 1、60、90、111、240 帧横坐标分别约 0、7.76、8.04、7.95、0.59 cm。第 61–120 帧左足平均竖直力 496.78 N，右足为零。可见支撑阶段确实完成向左移重，结束后接近中线。

首次捕获视口为空，已加入同帧重试。当前 OpenCV 构建无法读取 MP4，改用 FFmpeg 完整解码和核对分辨率、帧率、帧数。正式文件使用 v2，1280×720、30 fps、240 帧共 8 秒。已抽帧复核第 9、85、143、231 帧，双视角与左右足实测标注可见。第一版空文件不用于展示。下面的重复通过记录来自同一验收结果的录像重试。

本轮按动作难度安排 D2.1 M1 持续单脚，D2.2 M2 交替高抬膝，D2.3 M3/M4 前后迈步，D2.4 M5/M6 横移，D2.5 M7/M8 连续步与转身。每项先训练、独立复测、通过后再推进。不得放宽 [M 组评分](src/mobility_checks.py)。已通过的单项候选需另做共享策略验证，不能当成已有统一泛化权重。

[训练](support_train.py) 在 Isaac Sim 6.1 上采用 24,576 环境，120/30 Hz，60 步块、两块回放，世界模型 16,384 和策略 12,288 批量。按完整轨迹选优，额外用交叉熵法学习 [反馈增益](src/support.py)，按 128 个候选的均值和标准差更新分布。F1 上肢保持冻结，M 组腿部控制使用参考关节、速度前馈和实测状态反馈。继承 L5 世界模型和价值网络，D2.0 的模型内展开训练反馈残差，将其用于真实轨迹的幅度参与选优。同步步进时已跌倒的行不可再赢得本回合。训练代价和存活数仅作筛选。最终以独立 PhysX 的实测姿态、脚底、接触和评分为准。

输出在 `output/mimicnow_h1/<run>`，训练使用新目录。初次为 d21_a。每代 elite 文件包括候选及该代采集时的反馈网络，latest.pt 用于诊断最新学习状态。不要把 latest.pt 当作验收权重。

- 2026-12-29 00:09　M1 [独立实测](../../output/mimicnow_h1/d21_a_eval/result.json) 未通过 placement,events。完成 240/240 帧，连续净空 [74] 帧，水平平均误差 3.05 cm。

- 2026-12-29 00:09　M1 暂停后续关卡，需按实测失败原因修正并复验。

- 2026-12-29 00:10　M1 启动，[训练看板](../../output/mimicnow_h1/night_b_M1/dashboard.html)。

首轮 d21_a 共 7 代，末代 169 个候选跑满，最低显存余量 10.11%。12 次独立试验均未合格。最佳完整回合末帧两足偏差分别 6.08、6.18 cm，超过 5 cm。第 80 帧右足中心横向约 −1.80 cm，目标 −7.72 cm。第 144 帧左足横向约 13.69 cm，目标 7.72 cm。第二轮沿用最佳完整候选的控制参数与反馈网络，重新初始化优化器，缩小搜索范围，直接惩罚支撑缺失、踝位置偏差和落地窗口双脚接触缺失。两轮训练代价定义不同。独立 [评分入口](support_eval.py) 沿用原标准。

夜间入口为 [night.py](night.py)，首个修复批次前缀 night_b。检查 `output/mimicnow_h1/night_b.log`、同名 .err、各动作的 .log 和 events.jsonl。每一项子进程退出后才启动下一项。通过后使用实测 actual.npz 录制 1280×720、30 fps，再逐帧解码并用 FFmpeg 复查。失败时保留实测和失败原因，先修复再用新前缀运行。每次复测以对应目录 result.json 为准。

- 2026-12-29 00:21　M1 [独立实测](../../output/mimicnow_h1/night_b_M1_eval/result.json) 未通过 finish,events。完成 240/240 帧，连续净空 [78] 帧，水平平均误差 2.89 cm。

- 2026-12-29 00:21　M1 暂停后续关卡，需按实测失败原因修正并复验。

- 2026-12-29 00:22　M1 启动，[训练看板](../../output/mimicnow_h1/night_c_M1/dashboard.html)。

第二轮 18 代，末代 1,157 行完成，整卡最低空余 6.70%。单环境中最佳完整候选落脚偏差 6.04 cm，末段未保持双脚全程接触。第三轮 night_c 从该候选继续搜索，新增 `--landing`，训练抬膝与回落阶段的髋踝补偿，12,288 组参数各在两个世界位置复测，以均值 60% 和较差代价 40% 排序，仍为 24,576 环境。回放在采集期间复用最老块，训练时保留两块。夜间进程日志以最新前缀为准。

- 2026-12-29 00:32　M1 [独立实测](../../output/mimicnow_h1/night_c_M1_eval/result.json) 通过。完成 240/240 帧，连续净空 [82] 帧，水平平均误差 1.43 cm。

- 2026-12-29 00:32　流水线异常 night_c_M1_eval_render exited 1，后续关卡暂停。

- 2026-12-29 00:33　M1 [独立实测](../../output/mimicnow_h1/night_c_M1_eval/result.json) 通过。完成 240/240 帧，连续净空 [82] 帧，水平平均误差 1.43 cm。

- 2026-12-29 00:33　流水线异常 Video format，后续关卡暂停。

- 2026-12-29 00:33　M1 [720P 实测](../../media/recordings/Anon_H1_night_c_M1_eval_v2.mp4) 完整解码 240 帧。

- 2026-12-29 00:34　M2 启动，[训练看板](../../output/mimicnow_h1/night_e_M2/dashboard.html)。

当前批次 night_e 从 M1 合格候选初始化，使用 `python experiments/mimicnow_h1/night.py --prefix night_e --first 2 --prior output/mimicnow_h1/night_c_M1_eval/M1_support.pt --landing`。已启动，勿重复执行。按 M2 至 M8 串行运行，进程状态见 night_e.log 与 night_e.err。入口每次写入新的目录，失败时保留带原因的诊断录像并暂停推进。需要修复时用新前缀，--first 从失败项开始，--prior 指向经检查的候选。--refine 仅用于同一动作的小范围增益搜索，固定初始残差快照，学习循环另存诊断更新。

- 2026-12-29 00:49　M2 [独立实测](../../output/mimicnow_h1/night_e_M2_eval/result.json) 通过。完成 372/372 帧，连续净空 [21, 22, 22, 22] 帧，水平平均误差 1.69 cm。

- 2026-12-29 00:49　M2 [720P 实测](../../media/recordings/Anon_H1_night_e_M2_eval.mp4) 完整解码 372 帧。

- 2026-12-29 00:49　M3 启动，[训练看板](../../output/mimicnow_h1/night_e_M3/dashboard.html)。

- 2026-12-29 00:52　M3 [独立实测](../../output/mimicnow_h1/night_e_M3_eval/result.json) 通过。完成 174/174 帧，连续净空 [19] 帧，水平平均误差 1.00 cm。

- 2026-12-29 00:52　M3 [720P 实测](../../media/recordings/Anon_H1_night_e_M3_eval.mp4) 完整解码 174 帧。

- 2026-12-29 00:52　M4 启动，[训练看板](../../output/mimicnow_h1/night_e_M4/dashboard.html)。

- 2026-12-29 00:55　M4 [独立实测](../../output/mimicnow_h1/night_e_M4_eval/result.json) 通过。完成 174/174 帧，连续净空 [16] 帧，水平平均误差 0.68 cm。

- 2026-12-29 00:55　M4 [720P 实测](../../media/recordings/Anon_H1_night_e_M4_eval.mp4) 完整解码 174 帧。

- 2026-12-29 00:55　M5 启动，[训练看板](../../output/mimicnow_h1/night_e_M5/dashboard.html)。

- 2026-12-29 00:56　D2.2、D2.3 的单项数值与视频验收通过。[M2 抽帧](../../output/mimicnow_h1/night_e_M2_eval/frames.jpg) 可见两侧交替抬膝、落地及收尾，四次最高净空为 16.0–17.3 cm，膝角均超过 67°。[M3 前迈](../../output/mimicnow_h1/night_e_M3_eval/frames.jpg)、[M4 后迈](../../output/mimicnow_h1/night_e_M4_eval/frames.jpg) 第 57、77、168 帧可见摆动、落脚和双脚站稳，双视角均正常。各项使用各自选出的参数，未做统一权重复测。

- 2026-12-29 00:58　M5 [独立实测](../../output/mimicnow_h1/night_e_M5_eval/result.json) 通过。完成 174/174 帧，连续净空 [19] 帧，水平平均误差 0.77 cm。

- 2026-12-29 00:59　M5 [720P 实测](../../media/recordings/Anon_H1_night_e_M5_eval.mp4) 完整解码 174 帧。

- 2026-12-29 00:59　M6 启动，[训练看板](../../output/mimicnow_h1/night_e_M6/dashboard.html)。

- 2026-12-29 01:02　M6 [独立实测](../../output/mimicnow_h1/night_e_M6_eval/result.json) 通过。完成 174/174 帧，连续净空 [19] 帧，水平平均误差 0.73 cm。

- 2026-12-29 01:02　M6 [720P 实测](../../media/recordings/Anon_H1_night_e_M6_eval.mp4) 完整解码 174 帧。

- 2026-12-29 01:02　M7 启动，[训练看板](../../output/mimicnow_h1/night_e_M7/dashboard.html)。

- 2026-12-29 01:15　M7 [独立实测](../../output/mimicnow_h1/night_e_M7_eval/result.json) 通过。完成 336/336 帧，连续净空 [17, 17, 15, 17] 帧，水平平均误差 1.86 cm。

- 2026-12-29 01:16　M7 [720P 实测](../../media/recordings/Anon_H1_night_e_M7_eval.mp4) 完整解码 336 帧。

- 2026-12-29 01:16　M8 启动，[训练看板](../../output/mimicnow_h1/night_e_M8/dashboard.html)。

- 2026-12-29 01:16　D2.4 两项与 D2.5 的 M7 通过独立评分和录像复核。[M5 左移](../../output/mimicnow_h1/night_e_M5_eval/frames.jpg) 与 [M6 右移](../../output/mimicnow_h1/night_e_M6_eval/frames.jpg) 第 57、77、168 帧分别检查抬脚、落脚和站稳。[M7 四步](../../output/mimicnow_h1/night_e_M7_eval/frames.jpg) 检查四次交替抬脚、并脚与收尾，骨盆最终前移约 53.6 cm，目标 54 cm。三项均无双脚同时失去支撑的帧，双视角均正常。M8 仍在训练。

- 2026-12-29 01:19　M8 [独立实测](../../output/mimicnow_h1/night_e_M8_eval/result.json) 通过。完成 240/240 帧，连续净空 [18, 18] 帧，水平平均误差 1.23 cm。

- 2026-12-29 01:20　M8 [720P 实测](../../media/recordings/Anon_H1_night_e_M8_eval.mp4) 完整解码 240 帧。

- 2026-12-29 01:36　[M8 抽帧](../../output/mimicnow_h1/night_e_M8_eval/frames.jpg) 显示左右脚依次抬起、落地及双足站稳，骨盆终态左转 44.60°，目标 45°。D2.5 通过。训练、验收、录制进程均已退出。
