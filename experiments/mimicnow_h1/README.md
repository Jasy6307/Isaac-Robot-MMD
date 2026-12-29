# MimicNow-H1 · 爱音全身运动跟踪

**2026-12-29 · [U4.4.5 动态平衡](31-u445.md)**　[冻结第 144 轮](../../output/mimicnow_h1/U445/resume/policy0144.pt)，训练 275 → 296/327，留出 53 → 58/81，舞蹈维持 1/4。[720P 训练](../../media/recordings/Anon_H1_U445_train.mp4) · [留出](../../media/recordings/Anon_H1_U445_held.mp4) · [舞蹈](../../media/recordings/Anon_H1_U445_dance.mp4) · [训练及验收方法](31a-u445-method.md)

**2026-12-29 · [U4.4.4d 冻结权重泛化复测](30-u444d.md)**　U4.4.4b → c，真人留出 46 → 53/81，预留盲测 15 → 16/30，四段舞蹈均只通过 D02。[真人 720P](../../media/recordings/Anon_H1_U444d_human.mp4) · [舞蹈 720P](../../media/recordings/Anon_H1_U444d_dance.mp4) · [逐项表](../../output/mimicnow_h1/U444d/paired.csv)

**2026-12-29 · [U4.4.4c 真人动作逐级扩充](29-u444c.md)**　新增 24 → 80 → 160 → 240。统一权重正式通过 275/327，起点 230/327，旧版保持 86/87。训练来源回归，未做独立泛化测试。[720P 四列对比](../../media/recordings/Anon_H1_U444c.mp4) · [逐项表](../../output/mimicnow_h1/U444c/paired.csv) · [训练看板](../../output/mimicnow_h1/U444c/dashboard.html) · [锁定权重](../../output/mimicnow_h1/U444c/240/policy0072.pt)

**2026-12-29 · [U4.4.4a、b 前臂与骨盆姿态适配](28-u444.md)**　[训练方法](28a-u444-method.md)及 [Dashboard](../../output/mimicnow_h1/U444/dashboard.html)。锁定[累计第 240 轮 L](../../output/mimicnow_h1/U444/focus/policy0060.pt)，既有旧版保持 86/87、新版 5 → 81/87，先导原始 IK 13 → 16/24、新版 2 → 23/24。大倾角动作仍偏直。本轮覆盖 111 个训练来源，未评测新来源的泛化能力。[逐项验收](../../output/mimicnow_h1/U444/index.html) · [73 秒总览](../../media/recordings/Anon_H1_U444/compare.mp4) · [111 条录像播放页](../../media/recordings/Anon_H1_U444/index.html)

**2026-12-29 · [U4.4.3a–d 真人动作扩充与冻结 L 实测](27-u443.md)**　[参考库与质检](27a-u443-library.md)新增 300 条，冻结训练白名单 327 条。原留出 H03 隔离诊断。新 300 条平均支撑滑速 6.89 → 0.94 cm/s，但冻结 L 通过数 184 → 28，历史 109 条从 99 降至 6。保持旧版策略和既有默认入口，先验证姿态输入兼容性。 [逐条验收](../../output/mimicnow_h1/U443/index.html) · [720P 对比](../../media/recordings/Anon_H1_U443/comparison.mp4) · [源点位对照](../../media/recordings/Anon_H1_U443/source.mp4)

**2026-12-29 · [U4.4.2b 大型网络训练定型](26-u442b.md)**　后续 H1 训练默认 L，混合采样与冻结教师，初始学习率 0.000050，22,016 并行。5,000 槽压力测试每秒 143,297 步，最低显存余量 11.18%。复验原 82/91、新训练 12/12、新留出 5/6。舞蹈 1/4，沿用原冻结推理权重。 [训练看板](../../output/mimicnow_h1/U442b/dashboard.html) · [三列对比录像](../../media/recordings/Anon_H1_U442b.mp4) · [训练默认配置](../../output/mimicnow_h1/U442b/profile.json)

**2026-12-29 · [U4.4.0 至 U4.4.2 训练框架、防遗忘与扩容](25-u44.md)**　C/S 维持 82/91，新训练 12/12，新留出 5/6。只学新动作丢失 5 条旧动作，混合采样和混合加教师均保住旧动作。大库压力测试选用 24,064 并行，最低显存余量 12.60%，每秒 166,394 步。四段舞蹈沿用相同保护和补偿时从 2/4 降至 1/4，保留冻结 U4.3。[训练看板](../../output/mimicnow_h1/U44/dashboard.html) · [两片分段回看](../../media/recordings/Anon_H1_U44.html) · [防遗忘](../../media/recordings/Anon_H1_U44_forget.mp4) · [网络扩容](../../media/recordings/Anon_H1_U44_size.mp4) · [舞蹈回归](../../media/recordings/Anon_H1_U44_dance.mp4)

**2026-12-29 · [U4.3.1 与 U4.3.2 动态平衡验收](24-u432.md)**　冻结 U4.3 权重，未训练。两版真人标准动作均为 82/91，未新增失败。四段舞蹈完整通过从 0/4 提升到 1/4 和 2/4，U4.3.2 通过《极乐净土》和《IRIS OUT》。四段均参与过调参，默认策略保持原版。[三版同屏](../../media/recordings/Anon_H1_U432_dance_compare.mp4) · [舞蹈逐帧与受力曲线](../../media/recordings/Anon_H1_U432_dance.html) · [逐项查看 91 条](../../media/recordings/Anon_H1_U432.html)

**2026-12-29 · [U4.3 动态平衡排查](23-u43-balance.md)**　前臂扭转输入超出训练范围，腰腿指令受影响。保持手臂目标，单独屏蔽两侧扭转相关输入后，舞段累计步数从 118 增至 306，《极乐净土》通过。仅为冻结权重诊断，未训练或更改默认策略。[逐帧受力曲线](../../output/mimicnow_h1/U43balance/index.html)

**2026-12-29 · [修复四段舞蹈参考后复测](22-dance-fix.md)　参考质检 4/4，三版冻结策略完整通过均为 0/4。** U3 完成《极乐净土》4 秒舞段和 2 秒保持，关节误差仍超标。U4.3 动作步数从 146 降至 118。未训练。[逐帧浏览](../../media/recordings/Anon_H1_U43_dance_fixed.html) · [三版同屏](../../media/recordings/Anon_H1_U43_dance_fixed_compare.mp4) · [U4.3 修复前后](../../media/recordings/Anon_H1_U43_dance_fixed_before.mp4) · [参考修复前后](../../media/recordings/Anon_H1_U43_dance_fixed_targets.mp4)

**2026-12-29 · [四段舞蹈复测](21-u43-dance.md)　U3、U4.2、U4.3 均为 0/4。** 只统计 4 秒动作段，三版分别执行了 245、144、146 步，四段共 480 步。U4.3 颈臂更接近参考，平衡仍不足。未进行新训练。[逐帧浏览](../../media/recordings/Anon_H1_U43_dance.html) · [半速同屏](../../media/recordings/Anon_H1_U43_dance_slow.mp4) · [原速同屏](../../media/recordings/Anon_H1_U43_dance_compare.mp4) · [U4.3 与参考](../../media/recordings/Anon_H1_U43_dance_reference.mp4)

**2026-12-29 · [U4.3 真人动作接地与快速移动](20-u43.md)　首轮原 54/54，新录制 8/16，扩充训练 20/21。** [统一冻结权重](../../output/mimicnow_h1/U43/U4.3.pt) · [63 秒回放](../../media/recordings/Anon_H1_U43_focus.mp4) · [逐项查看 91 条](../../media/recordings/Anon_H1_U43.html) · [原 54 条](../../media/recordings/Anon_H1_U43_dev.mp4) · [新录制](../../media/recordings/Anon_H1_U43_new.mp4) · [扩充训练](../../media/recordings/Anon_H1_U43_extra.mp4) · [并行对比](../../output/mimicnow_h1/U43perf/dashboard.html)。9 条参考修复后通过首轮。新动作同参考 U4.2 为 4/16，U4.3 为 8/16，新高速子集 0/6。E05 平地改编在不同重置顺序下仍会失衡，见[补充复核](20-u43.md#单环境重复性检查)。

**2026-12-29 · [U4.2 足底接触、摆脚和动态制动](19-u42.md)　开发 42/42，新录制 5/12。** [冻结权重](../../output/mimicnow_h1/U42/U4.2.pt) · [逐项查看 54 条](../../media/recordings/Anon_H1_U42.html) · [开发组 720P](../../media/recordings/Anon_H1_U42_dev.mp4) · [新动作 720P](../../media/recordings/Anon_H1_U42_new.mp4)。D01、D05、D06 已修复并通过。相同参考下 U4.1 通过 40/42 和 4/12。新动作脚滑、摆脚改善，制动与落地恢复仍不稳。

**2026-12-29 · [U4.1 真人基础动作训练](18-u41.md)　开发集 30/30，新动作首测 9/12。** [冻结权重](../../output/mimicnow_h1/U41/U4.1.pt) · [逐项浏览 42 条](../../media/recordings/Anon_H1_U41.html) · [开发集录像](../../media/recordings/Anon_H1_U41_dev.mp4) · [新动作录像](../../media/recordings/Anon_H1_U41_new.mp4)。14 条参考已消除原警告。D01、D05、D06 提前终止，部分达标动作仍有脚滑与抬脚不足。

**2026-12-29 · [U4.0 真人标准动作首测](17-u4.md)　冻结 U3 通过 2/30。** [浏览全部动作和实测结果](../../media/recordings/Anon_H1_U4.html) · [CMU 720P](../../media/recordings/Anon_H1_U4_CMU.mp4) · [100STYLE 720P](../../media/recordings/Anon_H1_U4_100STYLE.mp4)。两项通过均为近静态姿势，16 条未触发参考质检警告的动作中也只有这两条达标。未训练新权重。

**2026-12-29 · [冻结 U3 真实舞蹈泛化首测](16-u3-dance.md)　0/4 完整通过。** [参考与实测对比](../../media/recordings/Anon_H1_U3dance.mp4) · [半速回放](../../media/recordings/Anon_H1_U3dance_half.mp4)。极乐净土跑完舞段后失衡，其余三段提前终止。

**2026-12-29 · [U3 最终冻结记录](15-u3.md)　回归 46/46，时长和节奏盲测 12/12，起落速度盲测 6/8。** [冻结权重](../../output/mimicnow_h1/U3/U3.pt) · [32 项实测录像](../../media/recordings/Anon_H1_U3.html)。12 帧快速起落时两侧均在第三次换脚失衡。

**2026-12-29 · [U2 训练与验收](14-u2.md)　回归 34/34，未见动作 9/12。** [按动作播放 46 项](../../media/recordings/Anon_H1_U2c.html) · [新动作录像](../../media/recordings/Anon_H1_U2c_H.mp4) · [冻结权重](../../output/mimicnow_h1/U2c/U2.pt)。双向转身、换起步脚和连续后退通过，延长单脚支撑与慢节奏抬膝仍有失衡。

**2026-12-29 · [冻结 U1 的新动作测试](13-holdout.md) 通过 7/12。** [播放全部 12 项，含失败片段](../../media/recordings/Anon_H1_U1_G.html)。步幅变化和斜向单步均通过，换侧、右转和连续换重仍有失衡。

**2026-12-29 · [U1 统一策略开发集复测 22/22](12-unified.md)** · [播放 22 项录像](../../media/recordings/Anon_H1_U1.html) · [U1.pt](../../output/mimicnow_h1/unified01/U1.pt)。同一冻结生成器按整段参考生成反馈参数，未验证未见动作。

此前 [D2.1–D2.5 单项验收 8/8 通过](11-support.md) · [独立控制器录像](../../media/recordings/Anon_H1_D2_20261229.html)。

**[D2.1 单脚支撑](11-support.md) 已通过。** [M1 实测视频](../../media/recordings/Anon_H1_night_c_M1_eval_v2.mp4) 完整 8 秒，右脚连续净空 2.73 秒。[D2.2 看板](../../output/mimicnow_h1/night_e_M2/dashboard.html) · [D2.0 默认 24,576 并行](configs/d20.json) · [性能报告](10-parallel.md)。

**H1 固定使用 Anon V4 人体。** 给定一段新的参考动作，经过离线重定向后，用同一份冻结权重驱动爱音在 Isaac Sim 中跳完全段并站稳。第一步先跑通一段开发动作，最终用未参与训练和调参的舞蹈检验动作泛化。H1 指 Human V1。

**2026-12-28，F1 已通过 L0–L5 和 T1–T8 全部 14 项回归。** 使用 [对称物理人体](configs/anon_h1_symmetric.usda)、[31 轴清单](configs/anon_v4.json) 和 [配置](configs/h1.yaml)。当前推理使用 [F1.pt](../../output/mimicnow_h1/fusion_v1/F1.pt)，保留原 [L5.pt](../../output/mimicnow_h1/lower_train01/L5.pt) 作为训练检查点。见 [复测与复现](08-fusion.md)、[720p 播放页](../../media/recordings/Anon_H1_F1_20261228_player.html) 和 [训练 Dashboard](../../output/mimicnow_h1/lower_train01/dashboard.html)。

阶段 C 使用示范初始化与局部世界模型。F1 沿用冻结的网络，分别分配上下肢指令，提前 0.2 秒读取横向参考。1.5 倍速踏步、下蹲前举、踏步挥手已通过。额外速度测试通过 3/4，1.55 倍速在收尾阶段失衡。未验证未见舞蹈、长距离行走或人物泛化。

**阶段 D 已启动。** [D1 动作库](../../output/mimicnow_h1/stage_d_m01/library/library.json) 收录 L/T 回归 14 条及 D2 首批移动参考 8 条。冻结 F1 测试 M1–M8 通过 0/8，原 L5 对照仍通过。见 [首批报告](09-stage-d.md) 和 [720p 目标与实测对照](../../media/recordings/Anon_H1_M1_M8_compare.html)。

## 运行路线

**默认使用 120 Hz 物理、30 Hz 控制，每次控制推进 4 个 PhysX 子步。** 动作参考与控制同为 30 Hz，末帧保持 2 秒（60 个控制步）。首轮按 [H1 训练参数](02-architecture.md#训练时间参数) 运行。200/50 Hz 仅作后续对照，无需先完成高频试验。

沿用本机 Windows 的 Isaac Sim、Isaac Lab 和 GPU PhysX，直接加载爱音 USD。在同一物理后端采集状态转移、闭环验证和回放。H1 不使用 MuJoCo、MuJoCo-Warp、Newton 或 MJCF 转换。无需先运行官方 G1 仿真。

1. 将源动作转换为爱音的 31 轴参考轨迹及足底接触标记。
2. 用 PhysX 执行动作，记录状态、控制量与下一状态。用这些样本训练短时动力学世界模型。
3. 在可微的神经网络世界模型中展开策略，优化策略和价值网络。梯度无需穿过 PhysX。
4. 冻结权重，让策略在 PhysX 逐步读取实际状态并控制人体。按原始物理轨迹计分，再映射到 PMX 蒙皮展示。

这是对 [MimicNow](https://github.com/wangyenjen/MimicNow) 学习方法的移植。官方实现绑定了另一套求解器和 G1 几何，无法直接切换配置运行。吞吐、显存和收敛时间均待本机测量。

## 文档导航

| 文档 | 要解决的问题 |
|---|---|
| [01 · 人体与物理基线](01-assets.md) | 现有爱音资产和训练环境能复用到哪里？ |
| [02 · 架构与接口](02-architecture.md) | 怎样用 PhysX 采样并在世界模型里训练？ |
| [03 · 动作库](03-motion-library.md) | 怎样生成质量可查、无数据泄漏的参考？ |
| [04 · 实施顺序](04-implementation.md) | 怎样用最少改动跑通第一个闭环？ |
| [05 · 验收协议](05-validation.md) | 怎样区分单段学会、多段共享和未见动作泛化？ |
| [06 · 基础动作](06-stage-c.md) | L0–L2 如何训练和验收？ |
| [07 · 下肢动作](07-lower.md) | L5 权重如何通过六项复测？ |
| [08 · 全身融合](08-fusion.md) | F1 如何组合动作、预读重心变化、复测 14 项和快速录像？ |
| [09 · 统一动作库与移动](09-stage-d.md) | 如何复现冻结 F1 的 M1–M8 基线，失衡发生在哪里？ |
| [10 · D2.0 并行训练](10-parallel.md) | 并行数、回放和更新批量如何选择？如何读 [性能看板](../../output/mimicnow_h1/d20_perf/dashboard.html)？ |
| [17 · U4.0 真人动作库](17-u4.md) | CMU 和 100STYLE 如何接入？如何分开查看参考可行性和冻结 U3 的实测表现？ |
| [18 · U4.1 真人基础动作](18-u41.md) | 14 条参考如何修复？同一权重能否跟踪真人站姿、上肢、移重和行走？ |
| [19 · U4.2 足底与制动](19-u42.md) | 哪些动作仍有滑动和提前落地？修复 3 条参考后，新录制上的改善有多大？ |
| [20 · U4.3 接地与快速移动](20-u43.md) | 如何修复悬空、滑移与滑板动作的地面适配？高速移动、转向、后退和急停的泛化效果如何？ |
| [21 · 四段舞蹈复测](21-u43-dance.md) | 同一批舞蹈上，U4.3 相比 U4.2 和上次跳舞用的 U3 有哪些变化？ |
| [22 · 舞蹈参考修复与复测](22-dance-fix.md) | 解决自碰撞、滑移和受力问题后，三版冻结策略的稳定性有何变化？ |
| [23 · U4.3 动态平衡排查](23-u43-balance.md) | 前臂扭转如何影响下肢指令？哪些干预能减少提前卸载并改善平衡？ |
| [24 · U4.3.1 与 U4.3.2](24-u432.md) | 输入保护和实测补偿分别改善了哪些舞段？91 条真人动作有无退化？ |
| [25 · U4.4.0 至 U4.4.2](25-u44.md) | 如何防止遗忘？扩容有无收益？哪档并行满足显存余量要求？ |
| [25a · 新真人小试集](25a-u44-pilot.md) | 18 条独立录制的训练、留出和参考动作质检如何复核？ |
| [26 · U4.4.2b 大型网络](26-u442b.md) | 大型网络的学习率与并行数如何选定？默认训练与旧动作、舞蹈回归表现如何？ |
| [27 · U4.4.3a–d](27-u443.md) | 409 条参考用同一份冻结 L 效果如何？新版为何退化，下一轮如何验收？ |
| [27a · 动作库](27a-u443-library.md) | 如何修正时基、骨盆和前臂，隔离 H03 并封存 327 条训练参考？ |

开发放在本目录，产物另建 `output/mimicnow_h1/<run_id>/`。原 V4、角色、官方源码、走跑、G1 与 R1 项目均只读引用。
