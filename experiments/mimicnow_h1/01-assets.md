# 01 · Anon V4 人体与物理基线

[目录](README.md) · [下一篇 · 架构](02-architecture.md)

## 固定输入

| 本机依据 | 用途 |
|---|---|
| [V4 物理入口](../../output/anon_physical_v4_plagenhoef_female_v1/anon_physical.usda) · [清单](../../output/anon_physical_v4_plagenhoef_female_v1/manifest.json) | 浮动骨盆、35 刚体、31 旋转关节、3 固定连接，总质量约 50.64 kg |
| [V2 走跑配置](../../output/anon_walk_run_scratch_right_phase_20261130/train/env_config.json) | 已有物理基线，开启手腕，120 Hz 物理、每 4 步控制一次，即 30 Hz |
| [Isaac Lab 环境](../../source/pmx_prototype/training/anon_lab_direct_env.py) · [任务实现](../../source/pmx_prototype/training/anon_locomotion_env.py) | 参考 PhysX 场景、批量复制、张量读写、关节目标、接触与重置 |
| [原始蒙皮](../../output/pmx_prototype/character.usdc) · [人体桥接](../../source/pmx_prototype/runtime/physical_character.py) | 628 个骨骼条目含形变与装饰骨。按绑定偏移恢复显示姿态 |

V4 是人体版本，V2 是已有走跑策略版本。**H1 入口为 [anon_h1_symmetric.usda](configs/anon_h1_symmetric.usda)**。这是叠加在原 V4 之上的 USD 覆盖层，需保留原层和角色引用。走跑入口仍使用原版。

[构建器](src/build_symmetric.py) 在 USD 的 X=0 平面镜像，取左右绑定点、局部质心、惯量张量和碰撞体的对称平均。重新计算父侧锚点，按镜像后的实际旋转轴对齐前臂和手腕。保持关节数量、质量、限位、驱动和碰撞排除关系。脚盒底面在初始姿态距地 3 mm。原始蒙皮与绑定骨不改动，后续显示用每个刚体相对原绑定姿态的差量恢复，不能直接覆盖蒙皮绑定点。

[物理清单](configs/anon_v4.json) 以 H1 坐标存储 rest、com、inertia、offset、axis 及脚盒采样点。名称含 usd 的碰撞矩阵和尺寸保留 USD 局部坐标。惯量单位 kg·m²，角度和角速度为 rad、rad/s，kp、kd 为每弧度及每弧度每秒的力矩系数。关节按原清单顺序排列，PhysX 实际索引须在阶段 B 读取。

## 静态审计

- 加载组合后的 USD 入口。统一米、秒、弧度、Z 向上。内部层可能显示 0.01 米和 Y-up 默认值，先核对世界变换。H1 将角色 −Y 前方统一旋转到 +X。
- 用原始绑定点复核量级。骨盆高约 92.85 cm，左大腿 38.00 cm、小腿 41.42 cm，髋宽 15.30 cm，左踝高 8.70 cm。绑定高度不能代替站立足底高度。
- 导出 31 轴对照表，包含父子局部变换、轴方向、正负号、零位、限位、驱动增益、力矩上限、镜像和 PhysX 索引。核对腰 3、颈 2、每腿 6、每臂 7，尤其是前臂旋转和手腕。区分 USD 角度属性与张量弧度，验证已知角差的驱动响应。
- 保留头和两手的固定变换。记录质量、质心和惯量坐标系。若固定连接被合并，复核总质量、质心及附着点。
- 分开记录物理脚盒（约 9.5 × 23 × 7 cm）和蒙皮鞋底。按左右腿骨骼权重筛选鞋底顶点，排除裙摆，交叉检查原生蒙皮。分别标记脚跟、前掌与脚尖。

## PhysX 运行时根节点

2026-12-28 首次探测发现，将 articulation 根 API 留在 Robot 容器时，本机 PhysX 自动选择 waist_pitch。把骨盆高度写到腰部会让初始脚底过低，造成异常弹起。[阶段 B 适配器](src/physx_env.py) 只在新场景中把根 API 和原自碰撞、求解迭代属性移到 Bodies/pelvis，启动时核对实际根和 35 个连杆。浮动骨盆的质心与连杆原点重合。原 USD 和阶段 A 清单保持不变。

关节和接触传感器都按实际名字映射。见 [四环境结果](../../output/mimicnow_h1/stage_b_batch02/result.json) 中的 dofs、links、read、write。读取顺序为 PhysX 张量按 read 取列，写入为 H1 张量按 write 取列。勿复用旧走跑环境的索引。

## PhysX 校准顺序

阶段 C 沿用阶段 B 的对称层、骨盆根和逐轴 effort/kp 动作尺度。每段只在第 0 帧写入初始状态，左右肩 roll 分别为 +0.59、−0.59 rad，其他主动轴为零。沿用物理入口的 3 mm 初始离地，参考骨盆高度为落地后的约 0.92853 m。评估关闭蒙皮显示，双腕位置使用物理手部固定连杆原点。

H1 默认沿用 120/30 Hz。PhysX 步长为 1/120 秒，控制目标保持 4 个物理步。用仿真时钟检查 30 个控制步恰好推进 120 个物理步、累计 1 秒，防止仿真器和任务层重复执行子步。记录逐轴阶跃、受控站立、单腿支撑、落地、自碰撞、力矩饱和和重置后首步。

若落地或接触异常，先排查单位、时间步、接触和目标保持。可单独试验 180/30 Hz（6 子步），保持控制及参考频率不变，检查提高物理精度的影响。200/50 Hz 留作完整频率对照。各组记录驱动参数，避免同时调整增益和频率。
